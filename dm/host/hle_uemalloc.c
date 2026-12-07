// Unreal Engine's allocator on a host malloc zone. Unreal's engine allocator is an FMallocBinned3 whose constructor reserves 37 GB of address space (74 pools of 512 MB), which a phone
// cannot give, and its pools are too uneven to shrink. patch_nso.py cuts the constructor call (CUTS) and, where the object is made at run time (UE 4.27: GCreateMalloc mallocs it on
// the first allocation), puts observation gate OBS_UE_MALLOC on the cut call (OBS): x0 is the new object there, and the host puts this vtable in it before anything calls it. Where the
// object is in the bss (Octopath Traveler 0), the row's fixed address is patched at load time instead. Every FMemory allocation reaches the object through its vtable
// (FPlatformMemory::BaseAllocator returns it, and the thread-local storage allocator calls its Malloc / Free slots); the guest's own trivial functions stay in the slots that do nothing.
// Two slot layouts, told apart by the build's row:
// Unreal Engine 5 (Octopath Traveler 0; the name getter at slot 22): 0-1 destructors, 2-5 FExec, 6 Malloc, 7 TryMalloc, 8 Realloc, 9 TryRealloc, 10 Free, 11 QuantizeSize, 12 GetAllocationSize,
// 13 Trim, 14 SetupTLSCachesOnCurrentThread, 15 ClearAndDisableTLSCachesOnCurrentThread, 16 InitializeStatsMetadata, 17 UpdateStats, 18 GetAllocatorStats, 19 DumpAllocatorStats,
// 20 IsInternallyThreadSafe, 21 ValidateHeap, 22 GetDescriptiveName, 23-25 OnMallocInitialized / OnPreFork / OnPostFork.
// Unreal Engine 4.26 / 4.27 (DRAGON QUEST VII Reimagined; the name getter at slot 19) has one FExec slot and no fork callbacks: 0-1 destructors, 2 Exec, 3 Malloc, 4 TryMalloc, 5 Realloc,
// 6 TryRealloc, 7 Free, 8 QuantizeSize, 9 GetAllocationSize, 10 Trim, 11 SetupTLSCachesOnCurrentThread, 12 ClearAndDisableTLSCachesOnCurrentThread, 13 InitializeStatsMetadata,
// 14 UpdateStats, 15 GetAllocatorStats, 16 DumpAllocatorStats, 17 IsInternallyThreadSafe, 18 ValidateHeap, 19 GetDescriptiveName, 20 OnMallocInitialized. Taken from Peanut's host
// (hle_uemalloc.c, layout UE4_27, measured on DQ7 1.2.0's main+0x5e4c0e8).
// Fixed addresses: each row runs only on the main build it was found in (AGENTS.md)
#include "hle.h"
#include <stdio.h>
#include <stdbool.h>
#include <malloc/malloc.h>
#include <stdatomic.h>

enum { UE5, UE4_27 };
// malloc_ .. get_size: the slots the host fills; try_malloc / try_realloc 0: no such slot; nothing: the slots that do nothing (Trim, the TLS cache setup and teardown, DumpAllocatorStats; 0 ends the list)
static const struct { int nslot, malloc_, try_malloc, realloc_, try_realloc, free_, quantize, get_size, nothing[4]; } k_lay[] = {
    [UE5]    = { 26, 6, 7, 8, 9, 10, 11, 12, { 13, 14, 15, 19 } },
    [UE4_27] = { 21, 3, 4, 5, 6, 7, 8, 9, { 10, 11, 12, 16 } },
};
// obj != 0: the allocator object in the bss, its vtable put in at load time (cut: the constructor call, a nop after the rewrite). obj == 0: the object is made at run time, and gate OBS_UE_MALLOC puts the vtable in
static const struct { const char *build, *what; int layout; uint64_t obj, vtable, cut; } k_ue[] = {
    // Octopath Traveler 0 1.0.5: the FMallocBinned3 object (main+0x68022c8, bss), its vtable (main+0x5b06f38, 26 slots), the cut constructor call (main+0x12e40, a nop after the rewrite)
    { "9fe60a212cff9b9a3656ab63d4f882e5", "Octopath Traveler 0 1.0.5", UE5, 0x68022c8, 0x5b06f38, 0x12e40 },
    // DRAGON QUEST VII Reimagined 1.2.0 (v131072): GCreateMalloc (main+0x32758b0) mallocs 0x1c38 bytes, the cut constructor call is main+0x32758dc (gate OBS_UE_MALLOC), the vtable main+0x5e4c0e8 (21 slots)
    { "f7ec03e4cb9de3bd8319d4e899d2e9cc", "DRAGON QUEST VII Reimagined 1.2.0", UE4_27, 0, 0x5e4c0e8, 0x32758dc },
};
enum { NSLOT = 26 };

static malloc_zone_t *g_zone;
static bool g_page_allocs;   // UE 4.27: page alignment outside the small pools (Peanut #236)
static _Atomic int64_t g_used, g_peak;   // bytes in use (usable sizes) and their high-water mark, for the [mem] line (one per 256 MB of new peak)
static void used(int64_t d) {
    int64_t after = atomic_fetch_add(&g_used, d) + d, peak = atomic_load(&g_peak);
    while (after > peak && !atomic_compare_exchange_weak(&g_peak, &peak, after)) {}
    if (after > peak && after >> 28 != peak >> 28) LOG("[mem] Unreal heap (host malloc zone) up to %.2f GB in use", after / 1073741824.0);
}
static size_t align_of(size_t n, uint32_t a) {   // 0 = DEFAULT_ALIGNMENT, 16 bytes as Binned3 gives
    // UE4 Binned3 uses virtual pages outside its small pools. SDK workspaces can depend on this stronger alignment
    if (g_page_allocs && (a > 16 || n > 128 * 1024) && a < 4096) return 4096;
    return a > 16 ? a : 16;
}
// A size of at least 16 gets 16-aligned memory from every malloc (jemalloc keeps an 8-byte class at 8-byte alignment; Unreal's FMemory promises 16 for every size, PhysX refuses a pointer that is not)
static size_t malloc16_size(size_t n) { return n < 16 ? 16 : n; }
static void *alloc(size_t n, uint32_t a) {
    size_t al = align_of(n, a);
    void *p = al == 16 ? malloc_zone_malloc(g_zone, malloc16_size(n)) : malloc_zone_memalign(g_zone, al, n ? n : 1);
    if (p) used((int64_t)malloc_size(p));
    return p;
}
static void release(void *p) { if (p) { used(-(int64_t)malloc_size(p)); malloc_zone_free(g_zone, p); } }
static void *realloc_aligned(void *p, size_t n, uint32_t a) {
    if (!p) return alloc(n, a);
    if (!n) { release(p); return NULL; }
    size_t old = malloc_size(p), al = align_of(n, a);
    if (al == 16) { void *q = malloc_zone_realloc(g_zone, p, malloc16_size(n)); if (q) used((int64_t)malloc_size(q) - (int64_t)old); return q; }
    if (!((uintptr_t)p & (al - 1)) && old >= n) return p;
    void *q = alloc(n, a); if (!q) return NULL;
    memcpy(q, p, old < n ? old : n); release(p); return q;
}

static void *m_Malloc(void *self, size_t n, uint32_t a) {
    (void)self; void *p = alloc(n, a);
    if (!p) die("Unreal heap: out of memory (%zu bytes, alignment %u, %.2f GB in use)", n, a, atomic_load(&g_used) / 1073741824.0);
    return p;
}
static void *m_TryMalloc(void *self, size_t n, uint32_t a) { (void)self; return alloc(n, a); }
static void *m_Realloc(void *self, void *p, size_t n, uint32_t a) {
    (void)self; void *q = realloc_aligned(p, n, a);
    if (!q && n) die("Unreal heap: out of memory in Realloc (%zu bytes, alignment %u, %.2f GB in use)", n, a, atomic_load(&g_used) / 1073741824.0);
    return q;
}
static void *m_TryRealloc(void *self, void *p, size_t n, uint32_t a) { (void)self; return realloc_aligned(p, n, a); }
static void m_Free(void *self, void *p) { (void)self; release(p); }
static size_t m_QuantizeSize(void *self, size_t n, uint32_t a) { (void)self; (void)a; return malloc_good_size(n); }
static bool m_GetAllocationSize(void *self, void *p, size_t *out) { (void)self; if (!p) return false; *out = malloc_size(p); return true; }
static void m_Nothing(void *self) { (void)self; }   // Trim (its bool argument is ignored), the thread-local cache setup and teardown, DumpAllocatorStats
static void *g_vt_storage[2 + NSLOT];   // the Itanium offset-to-top and RTTI words go before the address point
static void **const g_vt = g_vt_storage + 2;
static const char *g_what;

// Observation gate OBS_UE_MALLOC, on the cut constructor call: x0 = the object GCreateMalloc made, before anything calls it (read-only callback: it writes the object, not the registers)
static void obj_made(const uint64_t *regs) {
    *(void **)(uintptr_t)regs[0] = g_vt;
    static int once; if (!once++) LOG("%s: Unreal's allocator (FMallocBinned3 at %#llx) runs on a host malloc zone", g_what, (unsigned long long)regs[0]);
}

// The host's vtable over the guest's (the trivial slots stay the guest's), and the zone behind it
static void fill(const uint8_t *vtable, int L, const char *what) {
    g_page_allocs = L == UE4_27;
    memcpy(g_vt, vtable, sizeof g_vt[0] * k_lay[L].nslot);   // the relocated vtable
    g_vt[k_lay[L].malloc_] = (void *)m_Malloc; g_vt[k_lay[L].realloc_] = (void *)m_Realloc;
    g_vt[k_lay[L].try_malloc] = (void *)m_TryMalloc; g_vt[k_lay[L].try_realloc] = (void *)m_TryRealloc;
    g_vt[k_lay[L].free_] = (void *)m_Free;
    g_vt[k_lay[L].quantize] = (void *)m_QuantizeSize; g_vt[k_lay[L].get_size] = (void *)m_GetAllocationSize;
    for (int s = 0; s < 4 && k_lay[L].nothing[s]; s++) g_vt[k_lay[L].nothing[s]] = (void *)m_Nothing;
    g_zone = malloc_create_zone(0, 0); malloc_set_zone_name(g_zone, "guest Unreal heap"); g_what = what;
}

// Called once the modules are loaded and relocated, before any guest code runs
void dm_ue_malloc_install(void) {
    for (int i = 0; i < g_nmod; i++) if (!strcmp(g_mod[i].name, "main"))
        for (int k = 0; k < (int)(sizeof k_ue / sizeof k_ue[0]); k++) if (!strcmp(g_mod[i].build_id, k_ue[k].build)) {
            uint8_t *b = g_mod[i].base;
            if (!k_ue[k].obj) {   // the object is made at run time: gate OBS_UE_MALLOC (the rewriter's OBS row on the cut call) puts the vtable in
                if (!gate_obs_present(OBS_UE_MALLOC)) { LOG("[RED] %s: main is rewritten without the allocator gate OBS_UE_MALLOC (patch_nso.py CUTS + OBS): Unreal's own FMallocBinned3 runs", k_ue[k].what); return; }
                memcpy(g_vt_storage, b + k_ue[k].vtable - 2 * sizeof g_vt[0], 2 * sizeof g_vt[0]);   // keep the guest vtable's offset-to-top and RTTI words
                fill(b + k_ue[k].vtable, k_ue[k].layout, k_ue[k].what);
                gate_obs_set(OBS_UE_MALLOC, obj_made);
                return;
            }
            if (*(uint32_t *)(b + k_ue[k].cut) != 0xd503201f) { LOG("[RED] %s: main is rewritten without the allocator cut (patch_nso.py): Unreal's own FMallocBinned3 runs", k_ue[k].what); return; }
            fill(b + k_ue[k].vtable, k_ue[k].layout, k_ue[k].what);
            *(void **)(b + k_ue[k].obj) = g_vt;
            LOG("%s: Unreal's allocator (FMallocBinned3 at main+%#llx) runs on a host malloc zone", k_ue[k].what, (unsigned long long)k_ue[k].obj);
        }
}
