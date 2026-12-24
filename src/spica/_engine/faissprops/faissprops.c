/* faissprops: cache cudaGetDeviceProperties for FAISS's calls only.
 *
 * FAISS 1.8.0 calls cudaGetDeviceProperties uncached in faiss::gpu::should_use_raft() on every bfKnn call; under a
 * busy GPU each call can take tens to hundreds of ms (MORTH JH x AP: 439 calls, 16.5 s). An LD_PRELOAD shim would
 * also catch torch's calls into its own CUDA 12 runtime and hand it the CUDA 11.8 struct layout, so instead this
 * rewrites only the GOT slots of the loaded libfaiss*.so objects (their R_X86_64_JUMP_SLOT / GLOB_DAT relocations for
 * cudaGetDeviceProperties). Every other library keeps calling the real function.
 *
 * The first call per device runs the real function (the one the slot pointed at: libcudart.so.11.0) twice into
 * sentinel-filled buffers to measure the extent it writes; later calls copy those bytes. Failures and out-of-range
 * devices go straight to the real function and are not cached. faissprops_uninstall() puts the original pointers back.
 */
#define _GNU_SOURCE
#include <elf.h>
#include <link.h>
#include <pthread.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define MAXDEV 64
#define BUF 8192
#define MAXSLOT 16
typedef int (*fn_t)(void *, int);

static fn_t real = 0;
static unsigned char cache[MAXDEV][BUF];
static size_t extent[MAXDEV];
static int ready[MAXDEV];
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static long n_hits = 0, n_real = 0;
static void **slots[MAXSLOT];
static int n_slots = 0;

static int cached_props(void *prop, int device) {
  if (device < 0 || device >= MAXDEV) { __atomic_add_fetch(&n_real, 1, __ATOMIC_RELAXED); return real(prop, device); }
  pthread_mutex_lock(&mu);
  if (!ready[device]) {
    static unsigned char a[BUF], b[BUF];
    memset(a, 0xAB, BUF); memset(b, 0x54, BUF);
    int r1 = real(a, device), r2 = real(b, device);
    n_real += 2;
    if (r1 || r2) { pthread_mutex_unlock(&mu); return real(prop, device); }
    size_t e = 0;
    for (size_t i = 0; i < BUF; i++) if (a[i] != 0xAB || b[i] != 0x54) e = i + 1;
    if (e == 0 || e == BUF || memcmp(a, b, e) != 0) { pthread_mutex_unlock(&mu); return real(prop, device); }
    memcpy(cache[device], a, e); extent[device] = e; ready[device] = 1;
  }
  memcpy(prop, cache[device], extent[device]);
  n_hits++;
  pthread_mutex_unlock(&mu);
  return 0;
}

static int write_slot(void **slot, void *val) {
  long pg = sysconf(_SC_PAGESIZE);
  uintptr_t p0 = (uintptr_t)slot & ~(uintptr_t)(pg - 1);
  size_t len = ((uintptr_t)slot + sizeof(void *) - p0 + pg - 1) & ~(size_t)(pg - 1);
  if (mprotect((void *)p0, len, PROT_READ | PROT_WRITE)) return -1;
  __atomic_store_n(slot, val, __ATOMIC_SEQ_CST);
  mprotect((void *)p0, len, PROT_READ);   /* BIND_NOW objects keep their GOT in read-only RELRO */
  return 0;
}

static int patch_object(struct dl_phdr_info *info, size_t sz, void *data) {
  (void)sz; (void)data;
  const char *name = info->dlpi_name ? info->dlpi_name : "";
  const char *base = strrchr(name, '/'); base = base ? base + 1 : name;
  if (strncmp(base, "libfaiss", 8) != 0) return 0;
  ElfW(Addr) a = info->dlpi_addr;
  const ElfW(Dyn) *dyn = 0;
  for (int i = 0; i < info->dlpi_phnum; i++)
    if (info->dlpi_phdr[i].p_type == PT_DYNAMIC) dyn = (const ElfW(Dyn) *)(a + info->dlpi_phdr[i].p_vaddr);
  if (!dyn) return 0;
  ElfW(Addr) jmprel = 0, rela = 0, symtab = 0, strtab = 0; size_t pltsz = 0, relasz = 0;
  for (const ElfW(Dyn) *d = dyn; d->d_tag != DT_NULL; d++) switch (d->d_tag) {
    case DT_JMPREL: jmprel = d->d_un.d_ptr; break;   case DT_PLTRELSZ: pltsz = d->d_un.d_val; break;
    case DT_RELA: rela = d->d_un.d_ptr; break;       case DT_RELASZ: relasz = d->d_un.d_val; break;
    case DT_SYMTAB: symtab = d->d_un.d_ptr; break;   case DT_STRTAB: strtab = d->d_un.d_ptr; break; }
  /* glibc relocates these d_ptr entries in place on x86-64; add the load base only when it has not */
#define FIX(x) do { if ((x) && (x) < a) (x) += a; } while (0)
  FIX(jmprel); FIX(rela); FIX(symtab); FIX(strtab);
  if (!symtab || !strtab) return 0;
  const ElfW(Sym) *sym = (const ElfW(Sym) *)symtab; const char *str = (const char *)strtab;
  ElfW(Addr) tabs[2] = {jmprel, rela}; size_t sizes[2] = {pltsz, relasz};
  for (int t = 0; t < 2; t++) {
    if (!tabs[t]) continue;
    const ElfW(Rela) *r = (const ElfW(Rela) *)tabs[t];
    for (size_t i = 0; i < sizes[t] / sizeof(ElfW(Rela)); i++) {
      unsigned ty = ELF64_R_TYPE(r[i].r_info);
      if (ty != R_X86_64_JUMP_SLOT && ty != R_X86_64_GLOB_DAT) continue;
      if (strcmp(str + sym[ELF64_R_SYM(r[i].r_info)].st_name, "cudaGetDeviceProperties") != 0) continue;
      void **slot = (void **)(a + r[i].r_offset);
      fn_t cur = (fn_t)*slot;
      if (cur == cached_props || n_slots >= MAXSLOT) continue;
      if (real && cur != real) continue;            /* a different target than the first slot: leave it alone */
      if (!real) real = cur;
      if (write_slot(slot, (void *)cached_props) == 0) slots[n_slots++] = slot;
    }
  }
  return 0;
}

/* returns the number of GOT slots now routed through the cache (0: libfaiss not loaded / nothing patched) */
int faissprops_install(void) {
  pthread_mutex_lock(&mu);
  dl_iterate_phdr(patch_object, 0);
  int n = n_slots;
  pthread_mutex_unlock(&mu);
  return n;
}

int faissprops_uninstall(void) {
  pthread_mutex_lock(&mu);
  int n = 0;
  for (int i = 0; i < n_slots; i++) if (write_slot(slots[i], (void *)real) == 0) n++;
  n_slots = 0;
  pthread_mutex_unlock(&mu);
  return n;
}

long faissprops_hits(void) { return n_hits; }
long faissprops_real_calls(void) { return n_real; }
long faissprops_extent(int device) { return (device >= 0 && device < MAXDEV && ready[device]) ? (long)extent[device] : -1; }
