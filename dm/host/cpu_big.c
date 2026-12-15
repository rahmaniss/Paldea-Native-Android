// All threads of the process on the big cores, kept there. Default CPUs 4-7 (mask 0xF0); DM_BIG_CPUS=<hex mask> changes it, DM_CPU_BIG=off leaves the scheduler alone.
// Why one call at thread start is not enough: Android moves the process between the top-app, foreground and background cpusets as the app comes and goes, and the kernel
//   (cpusets.rst 1.9) lets a task that moves run on every CPU of its new cpuset, which cancels an earlier sched_setaffinity(). So the pin is kept:
//   1. a constructor pins the thread that loads the library (the Java main thread): affinity is inherited by pthread_create, so the glue thread, the game threads and the helpers
//      they start begin on the big cores, with no call at the point of creation;
//   2. dm_pin_big() at the start of the host's own threads (hle_thread.c thread_main) makes the inheritance not matter;
//   3. a supervisor (dm_big_start) looks at every thread in /proc/self/task every 250 ms, those of libraries and the runtime included, and pins again each one that is allowed
//      to run on any CPU outside the big ones. A mask that is already inside the big cores is left alone, so the narrower pins of android_main.c (pin_update: the main and
//      presenting threads on the fastest cores; load_boost) stay as they are;
//   4. dm_big_kick() (focus, resume, window) makes the supervisor look every 40 ms for half a second: the framework moves the process to its new cpuset a moment after the event.
// A pin that fails (EINVAL: the cpuset allows none of the big cores right now) is logged with the CPUs the thread may use, and tried again at the next look.
// Only libc and kernel calls (raw syscalls: no _GNU_SOURCE needed, any CPU count), so it builds with every host target; other than Linux the functions do nothing
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __linux__
#include <dirent.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int big_on(void) {
    static _Atomic int on = -1; int v = atomic_load(&on);
    if (v < 0) { const char *e = getenv("DM_CPU_BIG"); v = !(e && !strcmp(e, "off")); atomic_store(&on, v); }
    return v;
}
static uint64_t big_mask(void) {
    static _Atomic uint64_t m; uint64_t v = atomic_load(&m);
    if (!v) { const char *e = getenv("DM_BIG_CPUS"); v = e && *e ? strtoull(e, NULL, 16) : 0xF0u; if (!v) v = 0xF0u; atomic_store(&m, v); }
    return v;
}
static long set_tid(pid_t tid, uint64_t m) { return syscall(__NR_sched_setaffinity, tid, sizeof m, &m); }

// The calling thread onto the big cores (pid 0 = this thread only)
void dm_pin_big(void) { if (big_on()) set_tid(0, big_mask()); }
__attribute__((constructor)) static void big_ctor(void) { dm_pin_big(); }

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t g_cv; static int g_burst; static atomic_flag g_started = ATOMIC_FLAG_INIT; static _Atomic int g_up;
static uint64_t mono_ms(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (uint64_t)ts.tv_sec * 1000u + (uint64_t)ts.tv_nsec / 1000000u; }

// "Cpus_allowed_list" of one thread, for the log line of a pin that failed
static void allowed_list(pid_t tid, char *out, size_t n) {
    char p[64]; snprintf(p, sizeof p, "/proc/self/task/%d/status", (int)tid); snprintf(out, n, "?");
    FILE *f = fopen(p, "r"); if (!f) return;
    char l[160]; while (fgets(l, sizeof l, f)) if (!strncmp(l, "Cpus_allowed_list:", 18)) { char *v = l + 18; while (*v == ' ' || *v == '\t') v++; v[strcspn(v, "\n")] = 0; snprintf(out, n, "%s", v); break; }
    fclose(f);
}

// One look at every thread: returns how many were allowed outside the big cores (wide) and how many of those could not be pinned (failed)
static void sweep(int *wide, int *failed, pid_t *ftid, int *ferr) {
    *wide = *failed = 0; *ftid = 0; *ferr = 0;
    DIR *d = opendir("/proc/self/task"); if (!d) return;
    uint64_t m = big_mask(); struct dirent *de;
    while ((de = readdir(d))) {
        pid_t tid = (pid_t)atoi(de->d_name); if (tid <= 0) continue;
        uint64_t buf[16]; memset(buf, 0, sizeof buf);
        long n = syscall(__NR_sched_getaffinity, tid, sizeof buf, buf);
        if (n <= 0) continue;   // gone already
        int w = (buf[0] & ~m) != 0; for (long i = 1; i < n / 8; i++) if (buf[i]) w = 1;
        if (!w) continue;
        (*wide)++;
        if (set_tid(tid, m)) { int e = errno; if (e == ESRCH) { (*wide)--; continue; } if (!*failed) { *ftid = tid; *ferr = e; } (*failed)++; }
    }
    closedir(d);
}

static void *sup_main(void *a) {
    (void)a; prctl(PR_SET_NAME, "dm-bigcpu"); dm_pin_big();
    unsigned total = 0; uint64_t last_log = 0; int seen = 0;
    for (;;) {
        int wide, failed, ferr; pid_t ftid; sweep(&wide, &failed, &ftid, &ferr);
        total += (unsigned)(wide - failed);
        uint64_t now = mono_ms();
        if (wide && (!seen || now - last_log >= 5000)) {
            seen = 1; last_log = now;
            if (failed) { char al[160]; allowed_list(ftid, al, sizeof al); fprintf(stderr, "[cpu] big cores %#llx: %d of %d thread(s) could not be pinned (tid %d: %s, it may use CPUs %s); %u pinned again so far\n", (unsigned long long)big_mask(), failed, wide, (int)ftid, strerror(ferr), al, total); }
            else fprintf(stderr, "[cpu] big cores %#llx: %d thread(s) had been let onto other CPUs and are pinned again (%u so far)\n", (unsigned long long)big_mask(), wide, total);
        }
        pthread_mutex_lock(&g_mu);
        int ms = 250; if (g_burst > 0) { g_burst--; ms = 40; }
        struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); ts.tv_nsec += (long)ms * 1000000L; ts.tv_sec += ts.tv_nsec / 1000000000L; ts.tv_nsec %= 1000000000L;
        pthread_cond_timedwait(&g_cv, &g_mu, &ts);
        pthread_mutex_unlock(&g_mu);
    }
    return NULL;
}

// Starts the supervisor (once; later calls do nothing)
void dm_big_start(void) {
    if (!big_on() || atomic_flag_test_and_set(&g_started)) return;
    pthread_condattr_t ca; pthread_condattr_init(&ca); pthread_condattr_setclock(&ca, CLOCK_MONOTONIC); pthread_cond_init(&g_cv, &ca);
    pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setstacksize(&at, 128u << 10);
    pthread_t t; if (pthread_create(&t, &at, sup_main, NULL)) { atomic_flag_clear(&g_started); return; }
    pthread_detach(t); atomic_store(&g_up, 1);
}
// The app came to the front, got focus or a window: look at every thread now, and often for half a second (a no-op before dm_big_start)
void dm_big_kick(void) {
    if (!atomic_load(&g_up)) return;   // (not started: nothing to wake)
    pthread_mutex_lock(&g_mu); g_burst = 12; pthread_cond_signal(&g_cv); pthread_mutex_unlock(&g_mu);
}
#else
void dm_pin_big(void) {}
void dm_big_start(void) {}
void dm_big_kick(void) {}
#endif
