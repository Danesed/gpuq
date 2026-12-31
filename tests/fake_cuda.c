/* A fake NVIDIA driver with 8 GB, for tests/test_fillmem.py: libcuda.so.1 and libnvidia-ml.so.1. */
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static size_t used = 0;
int cuInit(int f) { char *d = getenv("FAKE_CUINIT_S"); if (d) usleep(atoi(d) * 1000000); return 0; }
int cuDeviceGet(int *d, int i) { *d = 0; return 0; }
int cuDeviceGetUuid_v2(void *u, int d) { memset(u, 1, 16); return 0; }
int cuCtxCreate_v2(void **c, int f, int d) { *c = (void *)1; return 0; }
int cuDevicePrimaryCtxRetain(void **c, int d) { *c = (void *)1; return 0; }
int cuDeviceTotalMem_v2(size_t *t, int d) { *t = (size_t)8 << 30; return 0; }
int cuMemAlloc_v2(unsigned long long *p, size_t n) {
  if (used + n > (size_t)8 << 30) return 2;
  used += n; *p = n; return 0; }
int cuMemFree_v2(unsigned long long p) { used -= p; return 0; }
int nvmlInit_v2(void) { return 0; }
int nvmlDeviceGetComputeMode(void *d, int *m) { char *e = getenv("FAKE_MODE"); *m = e ? atoi(e) : 0; return 0; }
int nvmlDeviceGetHandleByUUID(const char *u, void **d) { *d = (void *)1; return 0; }
/* the processes on the GPU: the numbers in the file $FAKE_PIDS */
int nvmlDeviceGetComputeRunningProcesses_v3(void *d, unsigned *n, void *b) {
  struct { unsigned pid; unsigned long long used; unsigned a, c; } *p = b;
  char *f = getenv("FAKE_PIDS"), t[200] = "", *x = t; int k = 0, fd = -1;
  extern int open(const char *, int, ...);
  if (f && (fd = open(f, 0)) >= 0) { t[read(fd, t, 199)] = 0; close(fd); }
  while ((*x) && k < 9) { p[k].pid = strtoul(x, &x, 10); p[k++].used = 1 << 28; while (*x == ' ') x++; }
  *n = k; return 0; }
