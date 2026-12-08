#!/usr/bin/env python3
# All of Mario's shaders → the "package directory" dmsh_build.py understands + the shader map + the translation query answer table (thread group / shared memory of compute shaders).
# Sources (a full scan, not relying on file names): every file under RomFS (.zs is zstd-decompressed first, Yaz0 is decompressed, SARC is expanded member by member) and ExeFS main (NSO, lz4-decompressed), looking for
#   · BNSH ('BNSH\0\0\0\0', carried by bfsha / particle effect esetb / UI layout blarc / embedded in main):
#       +0x60 grsc block; +0x7c variation count u32; +0x80 variation table pointer (pointers are relative to the BNSH start). A variation is 0x40 bytes; the binary program is at +0x10;
#       the binary program has 6 stage pointers from +0x08: vertex, hull, domain, geometry, pixel, compute; the stage code descriptor has +0x08 control pointer, +0x10 code area pointer, +0x18 code area length, +0x1c control length.
#   · BAHS (agl's sharcb: the agl / gsys resource packs, GameAglShader in the Secred pack): file header +0x1c code region start, +0x18 code region length;
#       each binary entry in the table area is 16 bytes {code offset (relative to the code region, 0x100-aligned), 0, control length 0x880 / 0x88c (3D World 0x848), signed offset of the control relative to this entry's address}.
#       Control sections are shared between programs, so pairing goes by entry, never by finding code from a control; entries are recognized by a triple check of "control magic + code magic + consistent lengths".
#   · Unity (UnityFS bundles and the serialized files under Data, read by unityfs.py): the Switch subprograms of each Shader object; the program code = a 0x60 header + one block per stage.
#       The header is 4 i32 ×6 arrays indexed by NVN stage (0 vertex 1 pixel 2 geometry 3 hull 4 domain 5 compute): [0] unused (0 or a scratch size), [1] block offset (from +0x60, -1 = no such stage), [2] control length, [3] code length;
#       block = control section + code area. A program's vertex / pixel stages form a pair. The game's own serialized files (data.unity3d, unity default resources) carry no type trees and borrow the bundles' Shader type tree of the same hash (second pass)
#       Before 2019.3 (Cuphead, Unity 2017.4; found by armyja, GitHub pull request #2) a subprogram holds one stage: program code = a 0x10 header {?, ?, control length, code length} + control section
#       + code area, and the stage is not in the code but in the Shader's m_ParsedForm (unity_stages)
#       Unity 2022 (Ace Attorney Investigations Collection, 2022.3) keeps the 0x60 header in the program code, but the blob also holds parameter entries, which unity_code_blobs leaves out
#   · MSHD (MercurySteam, Metroid Dread system/shd/*.bshdat): each stage = a control section (+0x20 = control length; sometimes a small compiler option table follows) + the code area starting at the next code header;
#       NV assembly text follows the first 0x880 bytes of the control section, and SASS disassembly text follows the code area. All 478 files hold "vertex, pixel" in pairs (1, 2 or 4 pairs), paired two by two in order
#   · G2S (Koei Tecmo's KTGL, Hyrule Warriors: Age of Calamity): GLSLC compiler outputs inside the IDRK entries of the RDB data files (zlib in chunks), see idrk_shaders
#   · SPKG (the older KTGL of Fire Emblem: Three Houses): shader packages of G2S containers, loose and inside the LINKDATA archive DATA0.bin / DATA1.bin, see kt_shaders and linkdata_jobs
#   · SDF (Capcom's RE Engine, Monster Hunter Rise): shader definitions inside the PAK archives (KPKA, entries zstd / deflate compressed), only the newest copy of each path, see kpka_jobs and sdf_shaders
#   · Trinity packs (Game Freak, Pokémon Legends: Z-A): BNSH inside the files of arc/data.trpfs (Oodle Mermaid, decoded by the game's own decoder in the Mac host), see trpfs_jobs and trinity_shaders
# Code area: 0x30 header + (graphics) 0x50 SPH + instructions; header magic 0x12345678 for graphics, 0x12345679 for compute. The control section starts with 0x98761234, +0x704 = code area length,
#   +0x700 = start of the c1 constant segment within the code area; for compute +0x748 thread group xyz (u32 ×3), +0x754 shared memory bytes (checked one by one against PC reflection on D2R's 22 compute shaders).
# Stage: BNSH uses the stage slot; BAHS uses bits 10..13 of SPH word 0 (1 vertex 2 hull 3 domain 4 geometry 5 pixel), and a compute header means compute.
# Key = sha256(first 0x880 bytes of the control section (its own length when control +0x20 says it is shorter, see ctl_len) + code area)[:16], the same as the host's prog_get: in this game many shaders share a control section but differ in code
#   (SecredUber's 16600 stage shaders have only 3079 distinct control sections, with 6367 cases of same control, different code), so hashing the control alone picks the wrong library.
# Output: <package dir>/<stage>_<source group>.bin, each record = 'BTCDBTCD' + header (+0x28 control length, +0x2c code length) padded to 0x38 + code area + control section, one copy per key;
#   map rows have the same columns as D2R's shader_map.tsv (column 5 records where the key first appeared); the answer table has one row per compute shader {"local", "shared"} (shared memory rounded up to 16 bytes, as D2R did).
# Usage: shader_split.py <RomFS dir> <ExeFS main> <output package dir> <output map> <output answer table> [<output pair table>]   (decompressing main needs lz4: run with dm's venv python)   Environment J=concurrency (default 8)
#   With an update: give RomFS and main as comma-separated lists (base game first, e.g. data/v0/RomFS,data/v327680/RomFS); the output is the union of both versions (see main())
#   Unity type trees need Unity's common string table, which is taken from the first main
#   A profile whose shader_map.tsv names only /ue_shaders/ archives (DRAGON QUEST VII Reimagined) with DM_SPLIT_TARGETED=1 takes the strict path (strict_ue_split): no RomFS scan, no fallback, an error unless its tables are the profile's
# Pair table: (vertex key, pixel key) of every BNSH variation (every Unity program); dmsh_build uses it to give vertex shaders the outputs their pixel shaders read but they do not write (see dmsh_build.py vs_pad)
import collections, concurrent.futures as cf, hashlib, json, os, re, struct, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../games')); import game as _game
GAME = _game.load()   # the current game profile (DM_GAME, required): source group rules and the table header note
GROUPS, NOTE = GAME.pairs('shader_groups'), GAME.get('shader_note')
GLSLC = GAME.get('shader_main_glslc', 'off') == 'on'   # GLSLC compiler outputs in main (glslc_shaders)
SEPARABLE = GAME.get('shader_separable', 'off') == 'on'   # single-stage programs combined per stage at draw time (separable_pairs)
CAPTURE = GAME.get('shader_glslc_capture', 'off') == 'on'   # GLSLC outputs the game compiles at run time, captured on the Mac (DM_GLSLC_CAPTURE, hle_glslc.c)
RAW_NVN = GAME.get('shader_raw_nvn', 'off') == 'on'   # shaders stored as bare control section + code area pairs, no container (raw_nvn_shaders)
NVN_CAPTURE = GAME.get('shader_nvn_capture', 'off') == 'on'   # shaders the game builds in memory (no game file, no GLSLC call), captured as NVN hands them over (DM_NVN_SHDUMP, nvn_mtl.m prog_get)
UE = GAME.get('shader_ue_decode', 'off') == 'on'   # Unreal Engine shader code archives, decoded on the Mac with the game's own Oodle (uepak.py, DM_OODLE_JOB, hle_oodle.c)

CTL_MAGIC, GFX_MAGIC, CS_MAGIC = bytes.fromhex('34127698'), bytes.fromhex('78563412'), bytes.fromhex('79563412')
STAGES = ['vs', 'hs', 'ds', 'gs', 'ps', 'cs']
SPH_STAGE = {1: 'vs', 2: 'hs', 3: 'ds', 4: 'gs', 5: 'ps'}
STAGE_NAME = {'vs': 'vertex', 'hs': 'hull', 'ds': 'domain', 'gs': 'geometry', 'ps': 'pixel', 'cs': 'compute'}   # shader_map.tsv column 3

def red(msg): sys.exit('[RED] ' + msg)

def ctl_len(ctl):
    """Number of control bytes in the key: control +0x20 holds the section's own length. Every control section of Mario, Fire Emblem Engage, Metroid Dread and 13 Sentinels is at least 0x880 bytes, so the first 0x880 are used;
    SDK 10's Super Mario 3D World + Bowser's Fury has 2,888 that are only 0x850 bytes (the bfsha in ShaderData, 6 layouts), with other data right after them, so only their own length is used (the same as the host's keys_hash)"""
    n = struct.unpack_from('<I', ctl, 0x20)[0]
    return n if 0x760 <= n < 0x880 else 0x880

def skey(ctl, code):
    return hashlib.sha256(ctl[:ctl_len(ctl)] + code).hexdigest()[:16]

def same_shader(a, b):
    """Two copies of one key hold the same shader: the code areas are equal, and so are the control sections up to their own length (control +0x20). Pokémon Legends: Z-A's UI layout archives
    (__ArchiveShader.bnsh inside the .truiv packs) give 104 KB control sections whose stage descriptor length runs 456 bytes past their own length, and those trailing bytes differ between copies"""
    # A control section whose own length runs past the shorter copy is compared over what the key covers (ctl_len): a shader the game handed to NVN is captured with
    #   0x880 control bytes, and the same shader in a file can carry more (Sword / Shield's system_resource fog.bnsh: 0xcd8). Comparing whole sections of different
    #   lengths stopped the second setup of every player whose game had captured it (#261: "key bcff56c018a00140 is the same but ... differs")
    (ca, ka), (cb, kb) = a, b
    n = struct.unpack_from('<I', ca, 0x20)[0] if len(ca) >= 0x24 else len(ca)
    if 0x760 <= n <= min(len(ca), len(cb)): return ka == kb and ca[:n] == cb[:n]
    return ka == kb and ca[:ctl_len(ca)] == cb[:ctl_len(cb)]

def check(where, st, ctl, code):
    """control section and code area consistent; returns the reason if not"""
    if ctl[:4] != CTL_MAGIC or len(ctl) < 0x24 or len(ctl) < ctl_len(ctl): return 'bad control section'   # PORTED from Peanuts: < 0x24 (ctl_len reads control +0x20) before ctl_len
    # a compute code area may have no header (SDK 10's Super Mario 3D World + Bowser's Fury and D2R: instructions start at +0; dmsh_build strips only a 0x12345679 header)
    if st == 'cs' and code[:4] in (CS_MAGIC, GFX_MAGIC) and code[:4] != CS_MAGIC or st != 'cs' and code[:4] != GFX_MAGIC: return 'code area header magic does not match the stage'
    if struct.unpack_from('<I', ctl, 0x704)[0] != len(code): return 'control +0x704 does not match the code area length'
    return None

def bnsh_shaders(d, base, label):
    if d[base + 0x60:base + 0x64] != b'grsc': red(f'{label} BNSH @{base:#x} has no grsc block')
    nvar, pvar = struct.unpack_from('<IQ', d, base + 0x7c)
    out = []
    for v in range(nvar):
        prog = struct.unpack_from('<Q', d, base + pvar + 0x40 * v + 0x10)[0]
        if not prog: continue
        for si, st in enumerate(STAGES):
            sc = struct.unpack_from('<Q', d, base + prog + 8 + 8 * si)[0]
            if not sc: continue
            pctl, pcode, ncode, nctl = struct.unpack_from('<QQII', d, base + sc + 8)
            ctl, code = d[base + pctl:base + pctl + nctl], d[base + pcode:base + pcode + ncode]
            why = check(label, st, ctl, code)
            if why: red(f'{label} BNSH @{base:#x} variation {v} {st}: {why}')
            out.append((f'{label}#BNSH@{base:#x}#var{v}', st, ctl, code))
    return out

def bahs_shaders(d, label):
    region, rsz = struct.unpack_from('<I', d, 0x1c)[0], struct.unpack_from('<I', d, 0x18)[0]
    if region + rsz > len(d): red(f'{label} BAHS code region out of bounds')
    out = []
    for a in range(0, region - 16, 4):
        off, z, csz, rel = struct.unpack_from('<IIIi', d, a)
        if z or not (csz in (0x880, 0x88c) or 0x760 <= csz < 0x880) or off % 0x100: continue   # control length: Mario 0x880 / 0x88c, 3D World's BAHS version 9 0x848
        c = a + rel
        if c < 0 or c + csz > region or d[c:c + 4] != CTL_MAGIC: continue
        n = struct.unpack_from('<I', d, c + 0x704)[0]
        if off + n > rsz: continue
        code, ctl = d[region + off:region + off + n], d[c:c + csz]
        st = 'cs' if code[:4] == CS_MAGIC else SPH_STAGE.get((struct.unpack_from('<I', code, 0x30)[0] >> 10) & 0xf) if code[:4] == GFX_MAGIC else None
        if not st or check(label, st, ctl, code): continue
        out.append((f'{label}#BAHS@{a:#x}', st, ctl, code))
    return out

def mshd_shaders(d, label):
    out, c = [], d.find(CTL_MAGIC)
    while c >= 0:
        nctl = struct.unpack_from('<I', d, c + 0x20)[0]
        g = d.find(GFX_MAGIC, c + nctl)
        if nctl < 0x880 or g < 0 or g - c - nctl > 0x400: red(f'{label} MSHD control section @{c:#x}: length {nctl:#x}, no code area header after it')
        ncode = struct.unpack_from('<I', d, c + 0x704)[0]
        ctl, code = d[c:c + nctl], d[g:g + ncode]
        st = SPH_STAGE.get((struct.unpack_from('<I', code, 0x30)[0] >> 10) & 0xf)
        if st != ('vs', 'ps')[len(out) % 2]: red(f'{label} MSHD @{c:#x}: stage {len(out)} is {st}, not alternating vertex / pixel')
        why = check(label, st, ctl, code)
        if why: red(f'{label} MSHD @{c:#x} {st}: {why}')
        out.append((f'{label}#MSHD#var{len(out) // 2}', st, ctl, code))
        c = d.find(CTL_MAGIC, g + ncode)
    if len(out) % 2: red(f'{label} MSHD: {len(out)} stages, not in pairs')
    return out

def glslc_shaders(d, label, need=True):
    """GLSLC compiler outputs (838 in 13 Sentinels' main read-only segment, one stage each): from the magic 0x19866891, +0x44 = the whole output's length; each output holds exactly one control section with the code area right after it (control +0x20 = control length).
    The magic is only 4 bytes and other games' mains have it too (Fire Emblem Engage has 11), so this runs only when the profile's shader_main_glslc is on, and keeps only outputs that pass the triple check.
    need: stop when there is none (main with shader_main_glslc on); a Koei Tecmo G2S container (idrk_shaders) may hold none.
    SDK 6's GLSLC (output version 0x1d.2, Fire Emblem: Three Houses) writes 0x848- and 0x850-byte control sections (ctl_len's lower range) and compute code with no 0x12345679 header: the instructions
    start at code +0 (the first word is a scheduling word), and the stage then comes from the control's thread group (+0x748), which only compute sections fill. Its few version-0x1d.0 outputs keep
    something else at control +0x20 (odd values such as 0x136b), so a length that is not a multiple of 4 is not a control length"""
    out = []
    for m in re.finditer(b'\x91\x68\x86\x19', d):
        h = m.start(); size = struct.unpack_from('<I', d, h + 0x44)[0]
        c = d.find(CTL_MAGIC, h, h + size) if 0x760 < size <= len(d) - h else -1
        if c < 0 or d.find(CTL_MAGIC, c + 4, h + size) >= 0: continue
        nctl, ncode = struct.unpack_from('<I', d, c + 0x20)[0], struct.unpack_from('<I', d, c + 0x704)[0]
        if nctl < 0x760 or nctl & 3 or c + nctl + ncode > h + size: continue
        ctl, code = d[c:c + nctl], d[c + nctl:c + nctl + ncode]
        headerless_cs = code[:4] not in (CS_MAGIC, GFX_MAGIC) and all(struct.unpack_from('<3I', ctl, 0x748))
        st = 'cs' if code[:4] == CS_MAGIC or headerless_cs else SPH_STAGE.get((struct.unpack_from('<I', code, 0x30)[0] >> 10) & 0xf) if code[:4] == GFX_MAGIC else None
        if not st or check(label, st, ctl, code): continue
        out.append((f'{label}#GLSLC@{h:#x}', st, ctl, code))
    if not out and need: red(f'{label}: the profile has shader_main_glslc on, but there is no GLSLC output')
    return out

IDRK, ZCHUNKED = b'IDRK0000', 0x100000
def idrk_entries(d):
    """Koei Tecmo RDB data files (Hyrule Warriors: Age of Calamity: asset/*.rdb.bin*, asset/data/*.file) are a run of IDRK entries: 'IDRK0000', u64 entry length, u64 stored length, u64 length,
    u32 0, u32 file KTID, u32 type KTID, u32 flags, a few parameter words, and the stored data at the end of the entry. Entries follow each other directly, some after padding (to 64 KB).
    → (start of the stored data, its end, flags) for each entry"""
    o = 0
    while o + 0x30 <= len(d):
        if d[o:o + 8] != IDRK:
            o = d.find(IDRK, o)
            if o < 0: return
        esz, csz = struct.unpack_from('<QQ', d, o + 8)
        yield o + esz - csz, o + esz, struct.unpack_from('<I', d, o + 0x2c)[0]
        o += esz

def idrk_data(d, a, b, flags, head=None):
    """An entry's data: flag 0x100000 = zlib in chunks (u32 stored length + a zlib stream each, a zero length ends; Age of Calamity's chunks inflate to at most 16 KB). head: only the first bytes"""
    import zlib
    if not flags & ZCHUNKED: return d[a:min(b, a + head) if head else b]
    out = []
    while a + 4 <= b:
        cs = struct.unpack_from('<I', d, a)[0]; a += 4
        if not cs: break
        if head: return zlib.decompressobj().decompress(d[a:a + min(cs, 1024)], head)
        out.append(zlib.decompress(d[a:a + cs])); a += cs
    return b''.join(out)

def idrk_shaders(path, label, out):
    """Koei Tecmo's KTGL keeps its shaders in G2S containers ('_S2G3000', type KTID 0x7bcd279f in Age of Calamity: 23,108 entries in three RDB files, 2.3 GB inflated), each a material's variations
    as GLSLC compiler outputs (glslc_shaders). One '_DOK0000' container (type KTID 0x20a6a0bb, the engine's system resources; once in system.rdb.bin and once in the update's .bin1) holds 151 bare
    GLSLC outputs without a G2S wrapper, among them 21 shaders the first battle draws. No other entry type holds any. The RDB files are up to 3.8 GB, so they are mapped rather than read,
    and only entries whose data starts with one of those two magics are inflated"""
    import mmap
    with open(path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as d:
        for a, b, flags in idrk_entries(d):
            if idrk_data(d, a, b, flags, 4) in (b'_S2G', b'_DOK'): out.extend(glslc_shaders(idrk_data(d, a, b, flags), f'{label}#IDRK@{a:#x}', need=False))

G2S, SPKG = b'_S2G3000', b'SPKG'
def kt_gz(d):
    """Koei Tecmo's older chunked zlib (Fire Emblem: Three Houses: the compressed entries of DATA1.bin and the patch*/…/*.gz files): u32 chunk size (0x10000), u32 chunk count, u32 inflated length,
    u32 stored length of each chunk, then the chunks at 0x80 alignment, each a u32 length + one zlib stream, or the plain bytes when the stored length equals the chunk's inflated length (a short last
    chunk, or one that does not compress). → the inflated data, or None when d is not in that form"""
    import zlib
    if len(d) < 16: return None
    cs, n, tot = struct.unpack_from('<III', d)
    if cs != 0x10000 or not n or n != (tot + cs - 1) // cs or 12 + 4 * n > len(d): return None
    sizes = struct.unpack_from(f'<{n}I', d, 12); o = (12 + 4 * n + 0x7f) & ~0x7f; out = []
    for i, s in enumerate(sizes):
        if o + s > len(d): return None
        if s == min(cs, tot - i * cs): out.append(bytes(d[o:o + s]))
        else:
            ln = struct.unpack_from('<I', d, o)[0]
            try: out.append(zlib.decompress(d[o + 4:o + 4 + ln]))
            except zlib.error: return None
        o = (o + s + 0x7f) & ~0x7f
    return b''.join(out)

def kt_shaders(d, label, out):
    """Three Houses' KTGL keeps its shaders in SPKG packages (patch*/nx/shader/*.spkg, and 132 entries of DATA1.bin), each holding G2S containers ('_S2G3000', as in Age of Calamity) of GLSLC outputs,
    and in '_SPK4100' packages without G2S (DATA1.bin entry 549, the post effects: 27 outputs); map and model archives in DATA1.bin carry packages of their own. So every inflated file or entry is
    searched for GLSLC outputs, and its SARC archives (the Nintendo layouts, 2D UI) for BNSH, as everywhere else"""
    z = kt_gz(d)
    if z is not None: d = z
    if b'\x91\x68\x86\x19' in d: out.extend(glslc_shaders(d, label, need=False))
    if d[:4] == b'SARC' or b'BNSH\0\0\0\0' in d: scan_blob(d, label, out)

def linkdata_jobs(path, rel, parts=64):
    """Three Houses' LINKDATA: DATA0.bin, beside DATA1.bin (6.9 GB), indexes it with 32-byte entries {u64 offset, u64 inflated length, u64 stored length, u64 compressed}. The entries are split into
    ranges of about equal stored size, one scan job each. → [(path, rel, (first entry, end entry)), …], or None when there is no index beside the file"""
    idx = os.path.join(os.path.dirname(path), 'DATA0.bin')
    if os.path.basename(path) != 'DATA1.bin' or not os.path.exists(idx): return None
    n = os.path.getsize(idx) // 32; step = os.path.getsize(path) / parts; jobs, lo = [], 0
    with open(idx, 'rb') as f: ents = [struct.unpack('<QQQQ', f.read(32)) for _ in range(n)]
    for i in range(1, n + 1):
        if i == n or ents[i][0] >= (len(jobs) + 1) * step: jobs.append((path, rel, (lo, i))); lo = i
    return jobs

def linkdata_shaders(path, rel, rng, out):
    import mmap
    with open(os.path.join(os.path.dirname(path), 'DATA0.bin'), 'rb') as f: idx = f.read()
    with open(path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as d:
        for i in range(*rng):
            off, n, stored, comp = struct.unpack_from('<QQQQ', idx, i * 32)
            if n: kt_shaders(d[off:off + (stored if comp else n)], f'/{rel}#{i}', out)

KPKA = b'KPKA'
SDF_STAGES = ['vs', 'hs', 'ds', 'gs', 'ps', 'cs']   # an SDF entry's stage offsets, in BNSH order
def kpka_entries(path):
    """Capcom's RE Engine PAK (Monster Hunter Rise: re_chunk_000.pak plus 16 .patch_NNN.pak, 19.6 GB): 'KPKA', u8 version 4, u8 0, u16 features (0: the table is not encrypted), u32 count, u32 fingerprint,
    then count 0x30-byte entries {u32 hash of the lower-case path, u32 hash of the upper-case path, u64 offset, u64 stored length, u64 length, u64 attributes, u64 checksum}.
    Attribute bits 0-3: 0 stored, 1 raw deflate, 2 zstd. → [(path hash, offset, stored length, length, attributes)]"""
    with open(path, 'rb') as f:
        h = f.read(16)
        if h[:4] != KPKA: return None
        ver, feat, n = h[4], struct.unpack_from('<H', h, 6)[0], struct.unpack_from('<I', h, 8)[0]
        if ver != 4 or feat: red(f'{path}: PAK version {ver}, features {feat:#x}: only version 4 with a plain entry table is known')
        t = f.read(0x30 * n)
    return [(lo | hi << 32, off, csz, usz, attr) for lo, hi, off, csz, usz, attr, _ in struct.iter_unpack('<IIqqqqQ', t)]

def kpka_data(d, e, head=None):
    """An entry's data (head: only its first bytes)"""
    import zlib
    _, off, csz, usz, attr = e; raw = d[off:off + csz]
    if attr & 0xf == 0: return raw[:head] if head else raw
    if attr & 0xf == 1: return zlib.decompressobj(-15).decompress(raw, head or 0)
    if attr & 0xf == 2:
        from compression import zstd
        if not head: return zstd.decompress(raw)
        return zstd.ZstdDecompressor().decompress(raw, max_length=head)
    red(f'PAK entry {e[0]:016x}: compression {attr & 0xf} is not known')

def kpka_jobs(files, parts=64):
    """The game reads its PAKs as one view: a path in a later patch PAK (re_chunk_000.pak.patch_NNN.pak, in name order after re_chunk_000.pak) replaces the same path hash in earlier ones.
    Only the newest copy of each path is scanned, so shaders of replaced files do not enter the tables. → ([(path, rel, entries), …] in about equal stored sizes, the PAK paths taken)"""
    paks = [(p, r) for p, r in files if p.endswith('.pak') and kpka_entries(p) is not None]
    if not paks: return [], set()
    view = {}
    for p, r in sorted(paks, key=lambda x: x[1]):
        for e in kpka_entries(p): view[e[0]] = (p, r, e)
    jobs, cur, size, step = [], collections.defaultdict(list), 0, sum(e[2] for _, _, e in view.values()) / parts
    for p, r, e in sorted(view.values(), key=lambda x: (x[1], x[2][1])):
        cur[(p, r)].append(e); size += e[2]
        if size >= step: jobs += [(p_, r_, tuple(es)) for (p_, r_), es in cur.items()]; cur, size = collections.defaultdict(list), 0
    jobs += [(p_, r_, tuple(es)) for (p_, r_), es in cur.items()]
    return jobs, {p for p, _ in paks}

def sdf_shaders(d, label):
    """RE Engine shader definition ('SDF\\0', 2,685 entries in Monster Hunter Rise's PAKs): u16 version 1, u16 entry count, u64, then 0x108-byte entries from +0x10. Entry +0x10: six u64 offsets
    (vertex, hull, domain, geometry, pixel, compute; 0 = no stage), each to {u32 control length, u32 code length} followed by the control section and the code area. Compute code has no header.
    The stages of one entry form a program, so its vertex / pixel stages are a pair"""
    ver, n = struct.unpack_from('<HH', d, 4); out = []
    if not ver and not n: return out   # an empty definition: 16 bytes, version 0, no entries
    if ver != 1: red(f'{label}: SDF version {ver}')
    for i in range(n):
        offs = struct.unpack_from('<6Q', d, 0x10 + 0x108 * i + 0x10)
        for st, o in zip(SDF_STAGES, offs):
            if not o: continue
            nctl, ncode = struct.unpack_from('<II', d, o); ctl, code = d[o + 8:o + 8 + nctl], d[o + 8 + nctl:o + 8 + nctl + ncode]
            why = check(label, st, ctl, code)
            if not why and st != 'cs' and SPH_STAGE.get((struct.unpack_from('<I', code, 0x30)[0] >> 10) & 0xf) != st: why = 'the SPH stage does not match the entry slot'
            if why: red(f'{label} SDF entry {i} {st}: {why}')
            out.append((f'{label}#SDF#var{i}', st, ctl, code))
    return out

def kpka_shaders(path, rel, ents, out):
    import mmap
    with open(path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as d:
        for e in ents:
            if e[3] >= 0x10 and kpka_data(d, e, 4) == b'SDF\0': out.extend(sdf_shaders(kpka_data(d, e), f'/{rel}#{e[0]:016x}'))

ONEPACK = b'ONEPACK\0'
def fb_field(d, t, i):
    """FlatBuffers: absolute offset of field i of the table at t, None when the field is absent"""
    vt = t - struct.unpack_from('<i', d, t)[0]
    if 4 + 2 * i >= struct.unpack_from('<H', d, vt)[0]: return None
    off = struct.unpack_from('<H', d, vt + 4 + 2 * i)[0]
    return t + off if off else None

def fb_vec(d, t, i):
    """FlatBuffers: (start, count) of the vector in field i"""
    p = fb_field(d, t, i)
    if p is None: return 0, 0
    p += struct.unpack_from('<I', d, p)[0]
    return p + 4, struct.unpack_from('<I', d, p)[0]

def fb_refs(d, t, i):   # the tables / strings a vector of offsets points at
    st, n = fb_vec(d, t, i)
    return [st + 4 * k + struct.unpack_from('<I', d, st + 4 * k)[0] for k in range(n)]

def fb_root(d, at=0): return at + struct.unpack_from('<I', d, at)[0]

def trpfs_jobs(files, parts=64, sources=None):   # TARGETED: sources = the profile map's RomFS sources (targeted_inputs): only the packs they name (and their same-type packs) are read
    """Game Freak's Trinity engine (Pokémon Legends: Z-A): almost everything is in arc/data.trpfs, packs of files, with arc/data.trpfd as their index, both FlatBuffers. The descriptor's root table:
    0 file hashes [u64], 1 pack names [string], 2 file infos [{0 pack index u64}] (in file hash order), 3 pack infos [{0 pack size u64, 1 file count u64}]. The file system: 'ONEPACK\\0', u64 offset of its
    root table {0 pack name hashes [u64], 1 pack offsets [u64]}, each pack a table of its own at its offset. A pack is named through its first file's hash (its own name hash is not a plain FNV-1a of the
    descriptor's name). → ([(path, rel, ((pack offset, pack name), …)), …] in about equal sizes, the paths taken)"""
    import mmap
    jobs, taken = [], set()
    for p, r in files:
        if not p.endswith('.trpfs') or not os.path.exists(p[:-1] + 'd'): continue
        with open(p, 'rb') as f:
            if f.read(8) != ONEPACK: continue
        fd = open(p[:-1] + 'd', 'rb').read(); fr = fb_root(fd)
        hashes = struct.unpack_from(f'<{fb_vec(fd, fr, 0)[1]}Q', fd, fb_vec(fd, fr, 0)[0])
        names = [fd[s + 4:s + 4 + struct.unpack_from('<I', fd, s)[0]].decode() for s in fb_refs(fd, fr, 1)]
        pack_of = {h: struct.unpack_from('<Q', fd, fb_field(fd, t, 0))[0] if fb_field(fd, t, 0) is not None else 0 for h, t in zip(hashes, fb_refs(fd, fr, 2))}
        sizes = [struct.unpack_from('<Q', fd, fb_field(fd, t, 0))[0] for t in fb_refs(fd, fr, 3)]
        with open(p, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as d:
            sr = fb_root(d, struct.unpack_from('<Q', d, 8)[0]); st, n = fb_vec(d, sr, 1)
            packs = []
            for off in struct.unpack_from(f'<{n}Q', d, st):
                pr = fb_root(d, off); h0 = fb_vec(d, pr, 0)
                if not h0[1] or struct.unpack_from('<Q', d, h0[0])[0] not in pack_of: red(f'{r}: the pack at {off:#x} has no file the descriptor lists')
                i = pack_of[struct.unpack_from('<Q', d, h0[0])[0]]; packs.append((off, names[i], sizes[i]))
        # TARGETED begin: a Trinity source in the map is '<archive path>#<pack name>#<file hash>#...'. Only the packs it names are read, and the packs of the same resource type
        # (the map records first appearances; another pack of the type can pair those shaders again). main() accepts the result only when its tables are the profile's byte for byte
        if sources is not None:
            prefix = r + '#'
            wanted = {s[len(prefix):].split('#', 1)[0] for s in sources if s.startswith(prefix)}
            if wanted and wanted.issubset(name for _, name, _ in packs):
                count = len(packs)
                suffixes = tuple({'.' + '.'.join(name.rsplit('.', 2)[-2:]) for name in wanted if name.count('.') >= 2 and name.endswith('.trpak')})
                packs = [pack for pack in packs if pack[1] in wanted or pack[1].endswith(suffixes)]
                print(f'targeted Trinity: /{r}: reading {len(packs):,} of {count:,} packs', flush=True)
        # TARGETED end
        cur, size, step = [], 0, sum(s for _, _, s in packs) / parts
        for off, name, s in sorted(packs):
            cur.append((off, name)); size += s
            if size >= step: jobs.append((p, r, tuple(cur))); cur, size = [], 0
        if cur: jobs.append((p, r, tuple(cur)))
        taken |= {p, p[:-1] + 'd'}
    return jobs, taken

_OODLE = None
def oodle(comp, n):
    """The game's own OodleLZ_Decompress (Trinity's packs are Oodle Mermaid, and Oodle is linked into main): one Mac host per worker process in its tool mode (dm/host/hle_oodle.c, DM_OODLE_SERVE),
    fed over a pipe. DM_OODLE_HOST = the host (a command line: an emulator's over adb, the phone's dmoodle), DM_OODLE_MODULES = the rewritten modules it loads (the NSP script sets both
    for profiles with shader_oodle on). DM_OODLE_FILTER = a magic (BNSH): files without it come back as None, never sent over the pipe (hle_oodle.c); None also when the host answers ~0"""
    global _OODLE
    if _OODLE is None:
        import tempfile
        host, mods = os.environ.get('DM_OODLE_HOST'), os.environ.get('DM_OODLE_MODULES')
        if not host or not mods: red('Oodle-compressed packs: set DM_OODLE_HOST (the Mac host, make -C dm/host GAME=<id> dmhost) and DM_OODLE_MODULES (the rewritten modules) to decode them with the game\'s own decoder')
        err = tempfile.TemporaryFile()
        import shlex
        _OODLE = (subprocess.Popen([w.strip('"') for w in shlex.split(host, posix=os.name != 'nt')] + [mods], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                                   env=dict(os.environ, DM_OODLE_SERVE=os.environ.get('DM_OODLE_FILTER') or '1')), err)
    p, err = _OODLE
    try:
        p.stdin.write(struct.pack('<QQ', len(comp), n)); p.stdin.write(comp); p.stdin.flush()
        got = struct.unpack('<Q', p.stdout.read(8))[0]
    except (BrokenPipeError, struct.error): got = None
    if got == (1 << 64) - 1: return None   # (DM_OODLE_FILTER: no shader in this file)
    if got != n:
        err.seek(0); red(f'the Oodle decoder in the Mac host failed on a {len(comp)} → {n} byte stream; ---- host output ----\n' + err.read().decode(errors='replace')[-3000:])
    return p.stdout.read(n)

def trinity_shaders(path, rel, packs, out):
    """A range of Trinity packs (trpfs_jobs). Pack table: 0 file hashes [u64], 1 files [{1 compression i8 (3 = Oodle; stored otherwise), 2 level u8, 3 length u64, 4 data [u8]}]; each file is scanned like a loose one"""
    import mmap
    with open(path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as d:
        for off, name in packs:
            pr = fb_root(d, off); hs = fb_vec(d, pr, 0)
            for k, t in enumerate(fb_refs(d, pr, 1)):
                c, ln = fb_field(d, t, 1), fb_field(d, t, 3)
                comp, n = (struct.unpack_from('<b', d, c)[0] if c is not None else 0), (struct.unpack_from('<Q', d, ln)[0] if ln is not None else 0)
                st, sz = fb_vec(d, t, 4)
                if comp == 3:
                    data = oodle(d[st:st + sz], n)
                    if data is None: continue
                elif sz == n: data = d[st:st + sz]
                else: red(f'/{rel}#{name}: file {k} has compression {comp} ({sz} → {n} bytes), which is not known')
                scan_blob(data, f'/{rel}#{name}#{struct.unpack_from("<Q", d, hs[0] + 8 * k)[0]:016x}', out)

def yaz0(s):
    """Yaz0 decompression (Super Mario 3D World + Bowser's Fury: almost all of RomFS is .szs = SARC wrapped in Yaz0). Pure Python runs at about 20–45 MB/s per core, under a minute for the whole 4.7 GB RomFS in parallel, and needs no extra dependency.
    Group header bits: 1 = one literal byte; 0 = back-reference, 2 bytes {length high nibble, 12-bit distance} (distance + 1); length 0 reads one more byte + 0x12, else + 2. Overlapping copies are expanded by their period"""
    n = int.from_bytes(s[4:8], 'big'); out = bytearray(); si = 16
    while len(out) < n:
        h = s[si]; si += 1
        for _ in range(8):
            if h & 0x80:
                out.append(s[si]); si += 1
            else:
                b1, b2 = s[si], s[si + 1]; si += 2
                dist, ln = ((b1 & 15) << 8 | b2) + 1, b1 >> 4
                if ln: ln += 2
                else: ln = s[si] + 0x12; si += 1
                st = len(out) - dist
                out += out[st:st + ln] if dist >= ln else (out[st:] * (ln // dist + 1))[:ln]
            if len(out) >= n: break
            h <<= 1
    return bytes(out[:n])

def sarc_members(d):
    hl, bom, size, doff = struct.unpack_from('<HHII', d, 4)
    n = struct.unpack_from('<H', d, hl + 6)[0]
    names = hl + 12 + 16 * n + 8
    for i in range(n):
        h, attr, s, e = struct.unpack_from('<IIII', d, hl + 12 + 16 * i)
        nm = d[names + (attr & 0xffffff) * 4:].split(b'\0')[0].decode('utf-8', 'replace') if attr >> 24 else f'#{i}'
        yield nm, d[doff + s:doff + e]

NV_STAGES = ['vs', 'ps', 'gs', 'hs', 'ds', 'cs']   # NVN stage order
COMMON, TREES = None, {}   # Unity common strings and borrowed type trees (given when the pool starts)
ZDICTS, _ZD = {}, {}       # zstd dictionaries by ID (given when the pool starts) and their digested form in this process

def _pool_init(common, trees, zdicts={}):
    global COMMON, TREES, ZDICTS
    COMMON, TREES, ZDICTS = common, trees, zdicts

def zs_dicts(romfs):
    """Tears of the Kingdom compresses its RomFS files with zstd dictionaries (the frame header names one, ID 1 for the shader packages). They ship as Pack/ZsDic.pack.zs:
    a SARC (itself plain zstd) of *.zsdic files, each a zstd dictionary (magic 0xEC30A437, then its ID). → {ID: dictionary}; {} without that file (Mario's .zs are plain zstd)"""
    p = os.path.join(romfs, 'Pack/ZsDic.pack.zs')
    if not os.path.exists(p): return {}
    try:
        from compression import zstd          # Python 3.14+
    except:
        from backports import zstd            # pip install backports.zstd
    d = zstd.decompress(open(p, 'rb').read())
    return {struct.unpack_from('<I', m, 4)[0]: m for _, m in sarc_members(d) if m[:4] == bytes.fromhex('37a430ec')}

def unzs(path):
    """A .zs file decompressed: frames without a dictionary through the zstd command as before, frames that name one with that dictionary from ZDICTS"""
    d = open(path, 'rb').read()
    fhd = d[4] if len(d) > 5 and d[:4] == bytes.fromhex('28b52ffd') else 0
    n, o = (0, 1, 2, 4)[fhd & 3], 6 - (fhd >> 5 & 1)   # dictionary ID size; it follows the window descriptor, which single-segment frames omit
    did = int.from_bytes(d[o:o + n], 'little')
    if not did: return subprocess.run(['zstd', '-d', '-c', '-q', path], capture_output=True, check=True).stdout
    try:
        from compression import zstd          # Python 3.14+
    except:
        from backports import zstd            # pip install backports.zstd
    if did not in ZDICTS: red(f'{path}: a frame needs zstd dictionary {did}, which Pack/ZsDic.pack.zs does not have')
    if did not in _ZD: _ZD[did] = zstd.ZstdDict(ZDICTS[did])
    return zstd.decompress(d, zstd_dict=_ZD[did])

def unity_program(code, where, stage=None):
    """Unity's Switch program code → [(stage, control, code)]; stage = the subprogram's stage from m_ParsedForm, which only the pre-2019.3 layout needs"""
    if len(code) >= 0x14 and code[0x10:0x14] == CTL_MAGIC:   # before 2019.3: 0x10 header + control section + code area, one stage
        if stage is None: red(f'{where}: pre-2019.3 subprogram whose stage is not in m_ParsedForm')
        nctl, ncode = struct.unpack_from('<2i', code, 8); a = 0x10; end = a + nctl + ncode
        ctl, cd = code[a:a + nctl], code[a + nctl:end]
        why = check(where, stage, ctl, cd) if end <= len(code) else 'block out of bounds'
        if why: red(f'{where} {stage}: {why}')
        if end != len(code): red(f'{where}: program code is {len(code):#x} bytes, but control section + code area end at {end:#x}')
        return [(stage, ctl, cd)]
    h = struct.unpack_from('<24i', code, 0); out = []; end = 0x60
    for i, st in enumerate(NV_STAGES):
        off, nctl, ncode = h[6 + i], h[12 + i], h[18 + i]
        if off == -1: continue
        a = 0x60 + off; ctl, cd = code[a:a + nctl], code[a + nctl:a + nctl + ncode]
        why = check(where, st, ctl, cd) if a + nctl + ncode <= len(code) else 'block out of bounds'
        if why: red(f'{where} {st}: {why}')
        out.append((st, ctl, cd)); end = max(end, a + nctl + ncode)
    if end != len(code): red(f'{where}: program code is {len(code):#x} bytes, but the stage blocks end at {end:#x}')
    return out

def unity_stages(o):
    """Shader object → {subprogram index: stage}, from the passes of m_ParsedForm (progVertex / progFragment / ... m_SubPrograms[].m_BlobIndex)"""
    m = {}
    for sub in (o.get('m_ParsedForm') or {}).get('m_SubShaders', []):
        for p in sub.get('m_Passes', []):
            for field, st in (('progVertex', 'vs'), ('progFragment', 'ps'), ('progGeometry', 'gs'), ('progHull', 'hs'), ('progDomain', 'ds')):
                for sp in (p.get(field) or {}).get('m_SubPrograms', []): m.setdefault(sp.get('m_BlobIndex'), st)
    return m

def unity_code_blobs(o):
    """Shader object → the subprogram indices that hold program code, or None when every entry does (before Unity 2022). Unity 2022 also keeps the parameters of each program in the blob
    as entries of their own (m_ParameterBlobIndices of each program), and the player's programs are m_PlayerSubPrograms[tier][].m_BlobIndex (Ace Attorney Investigations Collection, Unity 2022.3).
    Both fields came together: UnityPy's type trees for 2020.3.18 (Engage) and 2021.3 have neither, so older games read every entry as before"""
    progs = [p.get(f) or {} for sub in (o.get('m_ParsedForm') or {}).get('m_SubShaders', []) for p in sub.get('m_Passes', [])
             for f in ('progVertex', 'progFragment', 'progGeometry', 'progHull', 'progDomain')]
    if not any('m_ParameterBlobIndices' in p for p in progs): return None
    return {sp['m_BlobIndex'] for p in progs for tier in p.get('m_PlayerSubPrograms', []) for sp in tier}

def unity_shaders(d, label, out, trees):
    """Shaders in a UnityFS bundle or serialized file → out; raises NoTree when no type tree is available"""
    import unityfs
    if COMMON is None: red(f'{label}: a Unity asset, but main has no Unity common string table')
    sers = unityfs.bundle_files(d) if d[:8] == b'UnityFS\0' else [('', d)]
    for node, x in sers:
        if not unityfs.is_serialized(x): continue
        for cid, pid, o in unityfs.serialized_objects(x, COMMON, {unityfs.CLASS_SHADER, unityfs.CLASS_COMPUTE_SHADER}, trees):
            if cid == unityfs.CLASS_COMPUTE_SHADER:
                # Compute shaders (Risk of Rain 2, Unity 2021.3: 7 met at boot, its post-processing among them; none was in the tables, and the 3D picture stayed black): variants[] per renderer,
                # kernels[].variantMap[] per keyword set, each with its program code in the same stage-block layout as a Shader subprogram (only the cs block set)
                for vi, v in enumerate(o.get('variants', [])):
                    for kn in v.get('kernels', []):
                        for mi, m in enumerate(kn.get('variantMap', [])):
                            code = bytes((m.get('second') or {}).get('code') or b'')
                            if not code: continue
                            where = f'{label}{":" + node if node else ""}#{o.get("m_Name", "?")}#{kn.get("name", "?")}#var{vi}.{mi}'
                            out.extend((where, st, ctl, cd) for st, ctl, cd in unity_program(code, where, 'cs'))
                continue
            name = o['m_ParsedForm']['m_Name'] if 'm_ParsedForm' in o else o.get('m_Name', '?')
            stages = unity_stages(o)
            for plat, k, sp in unityfs.shader_programs(o, unity_code_blobs(o)):
                where = f'{label}{":" + node if node else ""}#{name}#var{plat}.{k}'
                code = unityfs.subprogram(sp)[4]
                out.extend((where, st, ctl, cd) for st, ctl, cd in unity_program(code, where, stages.get(k)))

def raw_nvn_shaders(d, label):
    """Shaders stored bare: a control section (its own length at +0x20) followed at once by its code area (length at control +0x704), no BNSH / BAHS container. Metro 2033 Redux keeps
    its 1,811 in shaders.nx this way (4A Engine). The stage is the Maxwell shader program header's type, as for captured shaders (nvn_captured)"""
    out = []
    for m in re.finditer(re.escape(CTL_MAGIC), d):
        c = m.start()
        if c + 0x708 > len(d): continue
        n, ncode = struct.unpack_from('<I', d, c + 0x20)[0], struct.unpack_from('<I', d, c + 0x704)[0]
        if n < 0x760 or c + n + ncode > len(d) or d[c + n:c + n + 4] not in (GFX_MAGIC, CS_MAGIC): continue
        ctl, code = d[c:c + n], d[c + n:c + n + ncode]
        st = 'cs' if code[:4] == CS_MAGIC else SPH_STAGE.get((struct.unpack_from('<I', code, 0x30)[0] >> 10) & 0xf)
        if st is None: red(f'{label} raw shader @{c:#x}: no stage in the shader program header')
        why = check(label, st, ctl, code)
        if why: red(f'{label} raw shader @{c:#x}: {why}')
        out.append((f'{label}#raw@{c:#x}', st, ctl, code))
    return out

def nvn_captured(cap):
    """Shaders captured as the game handed them to NVN (DM_NVN_SHDUMP: <key>.ctl, the 0x880-byte control section, and <key>.code, the code area). Pokémon Shield builds 45 of its shaders in memory
    through the intro (they match no game file, and its GLSLC is never called). The stage is the Maxwell shader program header's type (bits 10–13 of its first word, right after the 0x30-byte
    code header; compute code has no header and its own magic); for Shield's file shaders it agrees with the BNSH stage on every one checked (76 vertex, 88 pixel)"""
    names = sorted(f[:-5] for f in os.listdir(cap) if f.endswith('.code') and os.path.exists(os.path.join(cap, f[:-5] + '.ctl'))) if os.path.isdir(cap) else []
    # a first setup has none yet: the game captures them on its first run and the next setup translates them, so only an existing but empty capture dir is wrong
    if not names and os.path.isdir(cap): print(f'no captured shaders in {cap} yet: the shaders the game builds in memory get translated once it has run and saved them', flush=True)
    elif not names: print(f'no captured shaders yet ({cap}): the game captures the shaders it builds in memory on its first run, and the next setup translates them', flush=True)
    out = []; bad = 0
    for k in names:
        ctl, code = open(os.path.join(cap, k + '.ctl'), 'rb').read(), open(os.path.join(cap, k + '.code'), 'rb').read()
        st = 'cs' if code[:4] == CS_MAGIC else SPH_STAGE.get((struct.unpack_from('<I', code, 0x30)[0] >> 10) & 0xf) if len(code) >= 0x34 else None
        # A capture that cannot be read (a shader the game had not finished writing, a file cut short) is left out with a warning: one such file stopped every
        #   setup of that game until it was deleted by hand (#215: 4 of 320 on a Mali-G52, "no stage in the shader program header", "code area header magic does not
        #   match the stage"). The game captures it again when it builds it next time
        why = 'no stage in the shader program header' if st is None else check(f'nvn_capture/{k}', st, ctl, code) or (
              f'the key of the captured control section and code is {skey(ctl, code)}' if skey(ctl, code) != k else None)
        if why:   # (deleted, or the engine, which saves only shaders it has no file for, would never save a good copy)
            for ext in ('.ctl', '.code'):
                try: os.remove(os.path.join(cap, k + ext))
                except OSError: pass
            print(f'[RED] nvn_capture/{k}: {why}: left out and deleted (the game saves it again)', flush=True); bad += 1; continue
        out.append((f'/nvn_capture/{k}', st, ctl, code))
    if bad: print(f'captured shaders: {len(out)} read, {bad} left out (unreadable)', flush=True)
    return out

def gfpak_members(d):
    """Game Freak's GFLXPACK (Pokémon Sword / Shield: 7,699 .gfpak archives, 201,635 entries, every one LZ4; Pokémon Legends: Arceus: Oodle; the models' BNSH shaders are only inside them).
    Header: magic, version u32, relocated u32, file count i32, folder count i32, file table u64, hash table u64; file table entries of 24 bytes:
    level u16, compression u16 (0 none, 1 zlib, 2 LZ4 block, 3 Oodle), unpacked size u32, packed size u32, padding u32 (0xcc), data offset u64. Entries are named by hash only, so they are labelled by index"""
    import lz4.block, zlib
    nf, ftab = struct.unpack_from('<i', d, 0x10)[0], struct.unpack_from('<Q', d, 0x18)[0]
    for i in range(nf):
        lvl, typ, usz, csz, pad, off = struct.unpack_from('<HHIIIQ', d, ftab + 24 * i)
        raw = d[off:off + csz]
        if typ == 0: yield i, raw
        elif typ == 1: yield i, zlib.decompress(raw)
        elif typ == 2: yield i, lz4.block.decompress(raw, uncompressed_size=usz)
        elif typ == 3: yield i, oodle(raw, usz)   # Pokémon Legends: Arceus: the game's own Oodle decoder in the Mac host (profile shader_oodle)
        else: red(f'gfpak entry {i} compression {typ} not handled')

def scan_blob(d, label, out):
    if d[:8] == b'GFLXPACK':
        for i, m in gfpak_members(d):
            if m is not None: scan_blob(m, f'{label}#{i}', out)   # (None: the Oodle filter, DM_OODLE_FILTER, said it holds no shader: not sent over the pipe)
        return
    if d[:4] == b'Yaz0': d = yaz0(d)
    if d[:4] == b'SARC':
        for nm, m in sarc_members(d): scan_blob(m, f'{label}/{nm}', out)
        return
    if d[:4] == b'BAHS': out.extend(bahs_shaders(d, label)); return
    if d[:4] == b'MSHD': out.extend(mshd_shaders(d, label)); return
    if RAW_NVN and CTL_MAGIC in d and b'BNSH\0\0\0\0' not in d: out.extend(raw_nvn_shaders(d, label)); return
    for m in re.finditer(b'BNSH\0\0\0\0', d):
        size = struct.unpack_from('<I', d, m.start() + 0x1c)[0]
        if m.start() + size <= len(d) and d[m.start() + 0x60:m.start() + 0x64] == b'grsc': out.extend(bnsh_shaders(d, m.start(), label))

def group(label):
    """source group (second half of the package file name)"""
    if label.startswith('main'): return 'main'
    for k, g in GROUPS:   # the profile's shader_groups, first match wins
        if k in label: return g
    return 'other'

def ps_inputs(code):
    """Generic attributes a pixel shader reads: SPH words 6–13 are the input map, 8 bits for each of the 32 attributes (Ryujinx ShaderHeader.ImapTypes), non-zero = read; the translated MSL inputs are exactly user(locn<attribute>)"""
    return {i for i in range(32) if struct.unpack_from('<I', code, 0x30 + 4 * (6 + (i >> 2)))[0] >> ((i & 3) * 8) & 0xff}

def separable_pairs(keys):
    """Single-stage programs (13 Sentinels: each GLSLC output becomes a program with one stage, and BindProgram's stage bits combine vertex and pixel programs per draw) have their real pairs only at draw time.
    vs_pad uses only the union of the locations the paired pixel shaders read, so every vertex shader is paired with a "cover": the fewest pixel shaders whose read locations together equal those of all pixel shaders (greedy, ties go to the smaller key);
    padded that way, a vertex shader links with any pixel shader. All pairs would be 376 × 375 rows; the cover needs a few rows × 376"""
    ins = {k: ps_inputs(v[3]) for k, v in keys.items() if v[1] == 'ps'}
    left, cover = set().union(*ins.values()) if ins else set(), []
    while left:
        k = min(ins, key=lambda k: (-len(ins[k] & left), k)); cover.append(k); left -= ins[k]
    return {(v, p) for v in keys if keys[v][1] == 'vs' for p in cover}, cover

UE_TAG = {'SV': 'vs', 'SH': 'hs', 'SD': 'ds', 'SG': 'gs', 'SP': 'ps', 'SC': 'cs'}
def ue_shaders(d, label):
    """An Unreal Engine shader code archive with every shader decoded (Octopath Traveler 0: the two .ushaderbytecode files of its pak, whose shaders are Oodle-compressed; the NSP script decodes them
    on the Mac with the game's own Oodle, uepak.py): each shader is an LSLG record holding one stage's code area and control section (uepak.lslg); the stage is the record's tag (SV vertex,
    SP pixel, SC compute), checked against the archive entry's frequency. The engine combines vertex and pixel shaders per draw, so the profile pairs them with shader_separable"""
    import uepak
    a, out = uepak.archive(d), []
    for i, (off, size, raw, fr) in enumerate(a['shaders']):
        if size != raw: red(f'{label}: shader {i} is still compressed (an archive the NSP script has not decoded)')
        rec = uepak.lslg(d[a['code'] + off:a['code'] + off + size])
        if not rec: red(f'{label}: shader {i} is not an LSLG record')
        tag, ctl, code = rec; st = UE_TAG.get(tag)
        if not st or uepak.FREQ.get(fr) != st: red(f'{label}: shader {i} has tag {tag} but frequency {fr}')
        why = check(label, st, ctl, code)
        if why: red(f'{label}: shader {i} ({st}): {why}')
        out.append((f'{label}#UE{i}', st, ctl, code))
    return out

def var_pairs(found):
    """(vertex key, pixel key) within the same BNSH variation"""
    var = collections.defaultdict(dict)
    for where, st, ctl, code in found:
        if '#var' in where: var[where][st] = skey(ctl, code)
    return {(v['vs'], v['ps']) for v in var.values() if 'vs' in v and 'ps' in v}

def scan_file(args):
    """→ (relative path, {key: …}, pairs, extra); extra = this file's Unity type trees, or 'defer' (no type tree, scanned again in the second pass)"""
    path, rel = args[:2]
    with open(path, 'rb') as f: head = f.read(16)
    found = []; trees = {}
    if head[:8] == IDRK:
        idrk_shaders(path, '/' + rel, found)
        return rel, uniq_keys(found), var_pairs(found), trees
    if len(args) > 2 and head[:8] == ONEPACK:   # a range of Trinity packs (trpfs_jobs)
        trinity_shaders(path, rel, args[2], found)
        return rel, uniq_keys(found), var_pairs(found), trees
    if len(args) > 2 and head[:4] == KPKA:   # entries of an RE Engine PAK (kpka_jobs)
        kpka_shaders(path, rel, args[2], found)
        return rel, uniq_keys(found), var_pairs(found), trees
    if len(args) > 2:   # a range of LINKDATA entries (linkdata_jobs)
        linkdata_shaders(path, rel, args[2], found)
        return rel, uniq_keys(found), var_pairs(found), trees
    if head[:4] == SPKG or head[:4] == b'\0\0\1\0' and path.endswith('.gz'):   # Three Houses' loose shader packages and chunked zlib files (kt_shaders)
        kt_shaders(open(path, 'rb').read(), '/' + rel, found)
        return rel, uniq_keys(found), var_pairs(found), trees
    d = unzs(path) if path.endswith('.zs') else open(path, 'rb').read()
    if d[:4] == b'Yaz0': d = yaz0(d)
    if d[:8] == b'UnityFS\0' or (d[8:11] == b'\0\0\0' and __import__('unityfs').is_serialized(d)):
        import unityfs
        try: unity_shaders(d, '/' + rel, found, trees if not TREES else dict(TREES))
        except unityfs.NoTree: return rel, {}, set(), 'defer'
    elif b'BNSH\0\0\0\0' not in d and b'BAHS' not in d and d[:4] != b'MSHD' and not (d[:4] == b'SARC' and b'Yaz0' in d) and d[:8] != b'GFLXPACK' and not (RAW_NVN and CTL_MAGIC in d): return rel, {}, set(), {}   # a SARC may hold Yaz0 members; a GFLXPACK holds LZ4 members
    else: scan_blob(d, '/' + rel, found)
    return rel, uniq_keys(found), var_pairs(found), trees

def uniq_keys(found):
    uniq = {}
    for where, st, ctl, code in found:
        key = skey(ctl, code)
        if key in uniq and not same_shader(uniq[key][2:4], (ctl, code)): red(f'key {key} is the same but the control section or code area differs ({where})')
        uniq.setdefault(key, (where, st, ctl, code))
    return uniq

def nso_image(path):
    d = open(path, 'rb').read()
    if d[:4] != b'NSO0': return d   # already an image: the setup's rewritten main (patched/main.patched.bin, setup_game.py --shaders-only)
    import lz4.block
    flags = struct.unpack_from('<I', d, 0xc)[0]; segs = [struct.unpack_from('<III', d, 0x10 + i * 0x10) for i in range(3)]; csz = struct.unpack_from('<III', d, 0x60)
    img = bytearray(segs[2][1] + segs[2][2])
    for i, (fo, mo, sz) in enumerate(segs):
        raw = d[fo:fo + csz[i]]
        img[mo:mo + sz] = lz4.block.decompress(raw, uncompressed_size=sz) if flags >> i & 1 else raw
    return bytes(img)

def mem_wait(w):   # worker w > 0 waits while the phone is short of memory (DM_GATE_FLOOR_MB + DM_GATE_MB free, as dmsh_gate.c), so 4 GB phones scan with what fits
    if not w or 'DM_GATE_MB' not in os.environ: return
    need = int(os.environ.get('DM_GATE_FLOOR_MB', '300')) + int(os.environ['DM_GATE_MB'])
    while True:
        try:
            with open('/proc/meminfo') as f: free = next(int(l.split()[1]) // 1024 for l in f if l.startswith('MemAvailable:'))
        except (OSError, StopIteration, ValueError): return
        if free >= need: return
        time.sleep(0.25)
def pmap(J, fn, items, initargs):   # fn over items in J worker processes, results in order; Android's Python has no named semaphores (no process pools), so there the workers are forked directly
    try:
        import multiprocessing.synchronize
    except ImportError:
        import pickle, tempfile
        # Each result is written as soon as it is made, so a worker holds one file's shaders at a time and one the system kills keeps what it wrote. Android's low-memory
        # killer took one of 8 workers holding all their results (status 9, #43): the rest of a killed worker's share runs again alone, after the others are done
        def fork(part, w=0):
            fd, tmp = tempfile.mkstemp(suffix='.pk'); pid = os.fork()
            if not pid:
                try:
                    _pool_init(*initargs)
                    with os.fdopen(fd, 'wb') as f:
                        for x in part: mem_wait(w); pickle.dump(fn(x), f); f.flush()
                    os._exit(0)
                except BaseException:
                    import traceback; traceback.print_exc(); os._exit(1)
            os.close(fd); return pid, tmp
        def collect(tmp):   # the whole results in the file (a kill can cut the last one short)
            got = []
            with open(tmp, 'rb') as f:
                while True:
                    try: got.append(pickle.load(f))
                    except Exception: break
            os.unlink(tmp); return got
        parts = [items[w::J] for w in range(J)]
        kids = [fork(p, w) for w, p in enumerate(parts)]
        done = [(os.waitpid(pid, 0)[1], collect(tmp)) for pid, tmp in kids]
        out = [None] * len(items)
        for w, (st, got) in enumerate(done):
            for _ in range(3):
                if not (st and os.WIFSIGNALED(st)): break
                print(f'shader scan worker {w} was stopped (signal {os.WTERMSIG(st)}) after {len(got)} of {len(parts[w])} files: the rest again, alone', flush=True)
                pid, tmp = fork(parts[w][len(got):]); st = os.waitpid(pid, 0)[1]; got += collect(tmp)
            if st or len(got) != len(parts[w]): red(f'shader scan worker {w} failed ({st}, {len(got)} of {len(parts[w])} files)')
            out[w::J] = got
        return out
    with cf.ProcessPoolExecutor(J, initializer=_pool_init, initargs=initargs) as ex: return list(ex.map(fn, items, chunksize=16))

# ---- Strict targeted split of Unreal shader code archives (DRAGON QUEST VII Reimagined; PORTED from Peanuts' targeted path) ----
# The profile's shader_map.tsv names every shader's source as /ue_shaders/<archive>.ushaderbytecode#UE<index>: a profile whose sources are only these is split from those archives and nothing else.
# They are read from the stored archives in the pak that sits beside the profile's romfs_marker (LZ4, uepak.lz4_shader_records), the RomFS is not walked, main is only read for its build ID, and the three
# tables are compared with the profile's: anything missing, malformed or different is an error ([RED], exit 1), never a fallback to a scan of the RomFS files and never a partial success.
UE_SRC = '/ue_shaders/'

def profile_ue_archives():
    """{archive file name: highest #UE index its rows name} when every shader row of the profile's shader_map.tsv has a /ue_shaders/ source, else None (any other kind of profile)"""
    mp = str(GAME.table('shader_map.tsv'))
    if not os.path.isfile(mp): return None
    out = {}
    with open(mp, encoding='utf-8') as f:
        for ln in f:
            c = ln.rstrip('\n').split('\t')
            if len(c) < 5 or not c[0].endswith('.bin'): continue
            if not c[4].startswith(UE_SRC): return None
            name, sep, n = c[4][len(UE_SRC):].partition('#UE')
            if not sep or not n.isdigit() or not name.endswith('.ushaderbytecode'): red(f'shader_map.tsv: source {c[4]!r} is not <archive>.ushaderbytecode#UE<index>')
            out[name] = max(out.get(name, -1), int(n))
    return out or None

def main_build_id(path):
    """The build ID of an NSO (ExeFS main): header +0x40, 16 bytes (the same read as setup_game.py's version check)"""
    try:
        with open(path, 'rb') as f: h = f.read(0x50)
    except OSError as e: red(f'cannot read main {path}: {e}')
    if h[:4] != b'NSO0': return None   # the rewritten main of a finished setup (--shaders-only update: patched/main.patched.bin has no NSO header): no build ID to read
    return h[0x40:0x50].hex()

def strict_ue_split(archives, romfs, mainnso, pkg, mapout, factsout, pairsout):
    import uepak
    t0 = time.time(); name = GAME.get('name', GAME.id)
    if not pairsout: red(f'{name}: the pair table output is required (the profile\'s shader_pairs.tsv is compared)')
    for t in ('shader_map.tsv', 'shader_facts.tsv', 'shader_pairs.tsv'):
        if not os.path.isfile(str(GAME.table(t))): red(f'{name}: the profile has no {t}, which this split compares its output with')
    if not os.path.isdir(romfs): red(f'the RomFS directory {romfs} does not exist')
    # identity: the build of main must be one the profile's shader tables were made from (shader_versions), and the dump's title the profile's
    bid = main_build_id(mainnso)
    if bid is not None:   # a --shaders-only update has only the rewritten main (no NSO header): then the tables compared at the end are the check
        versions = GAME.words('shader_versions', '')
        known = {b['main']: b['display'] for v, b in GAME.builds().items() if 'main' in b and (not versions or v in versions)}
        if not known: red(f'{name}: the profile has no build row for its shader_versions ({" ".join(versions) or "none"})')
    if bid is not None and bid not in known: red(f'{name}: main\'s build {bid} is not a build the profile\'s shader tables were made from ({", ".join(f"{d} = {m}" for m, d in sorted(known.items()))}); this split takes no other build')
    nacp = os.path.join(os.path.dirname(os.path.abspath(romfs)), 'control.nacp')
    if os.path.isfile(nacp):
        with open(nacp, 'rb') as f: raw = f.read(0x3040)
        tid = struct.unpack_from('<Q', raw, 0x3038)[0] if len(raw) >= 0x3040 else None
        if tid is not None and tid != GAME.title_id: red(f'control.nacp holds title {tid:016X}, the profile is {GAME.title_id:016X} ({name})')
    if bid is None: print(f'targeted split: {name}, main is not an NSO (shaders-only update): build check skipped, the output is compared with the profile\'s tables instead', flush=True)
    else: print(f'targeted split: {name}, main build {bid} (version {known[bid]})', flush=True)
    # where: the pak beside the profile's romfs_marker; only that folder's paks are opened, no other RomFS file is read
    marker = GAME.get('romfs_marker', '')
    if not marker: red(f'{name}: the profile has no romfs_marker, which says where its Unreal paks are')
    marker_path = os.path.join(romfs, *marker.split('/'))
    if not os.path.isfile(marker_path): red(f'{marker} is not in {romfs}: these are not the RomFS files of {name}')
    pakdir = os.path.dirname(marker_path)
    try: views = uepak.pak_archives(pakdir, set(archives))
    except (OSError, ValueError, struct.error) as e: red(f'{pakdir}: {e}')
    try:
        missing = sorted(set(archives) - set(views))
        if missing: red(f'the paks in {pakdir} do not hold {", ".join(missing)}, which the profile\'s shader_map.tsv names; no other file is searched')
        keys, counts = {}, {}
        for an in sorted(archives):   # the order the NSP script's decoded folder lists them (Global after DOLL): the last copy of a key is the one kept
            label = UE_SRC + an; view = views[an].view
            try: a = uepak.archive(view, label)
            except (ValueError, struct.error) as e: red(f'{label}: {e}')
            counts[an] = len(a['shaders'])
            if archives[an] >= counts[an]: red(f'{label}: the profile names shader #UE{archives[an]}, the archive has {counts[an]:,} shaders')
            try:
                for i, rec, fr in uepak.lz4_shader_records(view, a, label):
                    r = uepak.lslg(rec)
                    if not r: red(f'{label}: shader {i} is an LSLG record whose layout is not read')
                    tag, ctl, code = r; st = UE_TAG.get(tag)
                    if not st or uepak.FREQ.get(fr) != st: red(f'{label}: shader {i} has tag {tag} but frequency {fr}')
                    if ctl[4:8] == b'\xc9\0\0\0': red(f'{label}: shader {i} has an NVN2 control section, whose key Peanuts hashes differently (key_ctl); that is not ported, and this profile has none')
                    why = check(label, st, ctl, code)
                    if why: red(f'{label}: shader {i} ({st}): {why}')
                    keys[skey(ctl, code)] = (f'{label}#UE{i}', st, ctl, code)   # last_entries: the last copy of a key stays
            except (ValueError, struct.error) as e: red(str(e))
    finally:
        for m in views.values(): m.close()
    print('unreal archives: ' + ', '.join(f'{an} {n:,} shaders' for an, n in sorted(counts.items())) + f'; {len(keys):,} distinct keys; decoded in {time.time() - t0:.1f} s', flush=True)
    per_src = collections.Counter(group(v[0]) for v in keys.values())
    emit(keys, set(), per_src, pkg, mapout, factsout, pairsout, True)   # no '#var' in a UE source: no variation pairs, only the separable ones (Unreal pairs its shaders at draw time)
    why = profile_differs(mapout, factsout, pairsout)
    if why: red(f'{name}: {why}; no other file is scanned instead')
    print(f'targeted split: its tables are the profile\'s, byte for byte ({time.time() - t0:.1f} s)', flush=True)

class Untargeted(Exception): pass   # the targeted scan cannot be taken (the reason is the message)
NOT_ROMFS = ('/glslc_capture/', '/ue_shaders/', '/nvn_capture/', '/nvn_shdump')   # map sources that are no RomFS file (main's have no leading '/')

def targeted_inputs(files):
    """DM_SPLIT_TARGETED=1: ({RomFS files that hold the shaders of the profile's shader_map.tsv, plus the profile's shader_files.tsv ones}, {the map's RomFS sources without their leading '/'}).
    Raises Untargeted when the profile has no map or the map names a file the dump lacks"""
    mp = str(GAME.table('shader_map.tsv'))
    if not os.path.isfile(mp): raise Untargeted('the profile has no shader_map.tsv')
    rels, sources, want = {r for _, r in files}, set(), set()
    with open(mp, encoding='utf-8') as f:
        for ln in f:
            c = ln.rstrip('\n').split('\t')
            if len(c) > 4 and c[0].endswith('.bin') and c[4].startswith('/') and not c[4].startswith(NOT_ROMFS): sources.add(c[4][1:])
    for s in sorted(sources):
        bounds = [m.start() for m in re.finditer(r'[/#:]|@0x[0-9a-f]+', s)] + [len(s)]   # the file is a prefix of the source: it ends at a '/', '#', ':' or the end
        r = next((s[:i] for i in reversed(bounds) if s[:i] in rels), None)
        if r is None: raise Untargeted(f"the profile's shader_map.tsv names /{s}, and the dump has no such file")
        want.add(r)
    fl = str(GAME.table('shader_files.tsv'))   # files that hold only copies of shaders found earlier, but whose variations can pair them anew (a full split's list), when the profile has it
    if os.path.isfile(fl):
        with open(fl, encoding='utf-8') as f: want |= {r for r in (ln.rstrip('\r\n') for ln in f if not ln.startswith('#')) if r in rels}
    return want, sources

def tables_data(text): return [ln for ln in text.splitlines() if not ln.startswith('#')]   # a table's lines less its comment lines

def profile_differs(mapout, factsout, pairsout):
    """None when each table the targeted scan wrote is the profile's byte for byte (comment lines left out; a table the profile does not have is not compared), else why not"""
    for name, path in (('shader_map.tsv', mapout), ('shader_facts.tsv', factsout), ('shader_pairs.tsv', pairsout)):
        p = str(GAME.table(name))
        if not path or not os.path.isfile(p): continue
        with open(p, encoding='utf-8', errors='replace', newline='') as f: want = tables_data(f.read())
        with open(path, encoding='utf-8', errors='replace', newline='') as f: got = tables_data(f.read())
        if want != got:
            n = next((i for i, (a, b) in enumerate(zip(want, got)) if a != b), min(len(want), len(got)))
            a, b = (want[n] if n < len(want) else '(end)'), (got[n] if n < len(got) else '(end)')
            return f"made a {name} that differs from the profile's ({len(got)} lines against {len(want)}; first difference at line {n + 1}: profile {a[:100]!r}, targeted {b[:100]!r})"
    return None

def main():
    mapout, factsout = sys.argv[4:6]; pairsout = sys.argv[6] if len(sys.argv) > 6 else None
    if os.environ.get('DM_SPLIT_TARGETED') == '1':
        archives = profile_ue_archives()   # a profile of Unreal shader code archives only (DRAGON QUEST VII Reimagined): strict, no fallback to a scan of the RomFS
        if archives:
            if len(sys.argv) < 6 or ',' in sys.argv[1] or ',' in sys.argv[2]: red('usage: shader_split.py <RomFS dir> <ExeFS main> <package dir> <map> <facts> <pairs> (one RomFS and one main: this profile is split from its archives only)')
            strict_ue_split(archives, sys.argv[1], sys.argv[2], sys.argv[3], mapout, factsout, pairsout); return
        try:
            scan(True); why = profile_differs(mapout, factsout, pairsout)
        except Untargeted as e: why = str(e)
        except SystemExit as e: why = f'the targeted scan stopped ({e.code})'
        except Exception as e: why = f'the targeted scan failed ({type(e).__name__}: {e})'   # (the full scan then runs, and ends the way it always did if the failure was not the targeted one's)
        if why is None: print('targeted split: its tables are the profile\'s, byte for byte', flush=True); return
        print(f'targeted split: not taken, {why}; every file is scanned', flush=True)
    scan(False)

def scan(targeted=False):
    romfs_l, main_l, pkg, mapout, factsout = sys.argv[1:6]
    pairsout = sys.argv[6] if len(sys.argv) > 6 else None
    # Several versions (base game + update): the RomFS and main arguments are comma-separated and paired one to one; the output is their union (keys are content hashes, shaders shared by versions appear once).
    # The first version's source column is unchanged; later versions are prefixed with their workspace directory name (e.g. v327680): /v327680/Shader/…, main@v327680. They sort after the first version, so existing rows keep their package indices.
    romfs_v, main_v = romfs_l.split(','), main_l.split(',')
    if len(romfs_v) != len(main_v): red(f'{len(romfs_v)} RomFS and {len(main_v)} main: they must pair one to one')
    files, results, common = [], [], None
    for i, (romfs, mainnso) in enumerate(zip(romfs_v, main_v)):
        tag = os.path.basename(os.path.dirname(os.path.abspath(romfs))) if i else ''
        files += sorted((os.path.join(dp, f), (tag + '/' if tag else '') + os.path.relpath(os.path.join(dp, f), romfs)) for dp, _, fs in os.walk(romfs) for f in fs)
        img = nso_image(mainnso) if mainnso != '-' else b''   # ('-': no main, e.g. the RomFS of mods)
        if not i and img:
            import unityfs
            try: common = unityfs.common_strings(img)
            except ValueError: common = None   # not a Unity game
        found = []; scan_blob(img, 'main' + ('@' + tag if tag else ''), found)
        if GLSLC: found += glslc_shaders(img, 'main' + ('@' + tag if tag else ''))
        if CAPTURE:   # GLSLC outputs the game compiles at run time, captured on the Mac (hle_glslc.c): <version dir>/glslc_capture, or DM_GLSLC_CAPTURE
            cap = os.environ.get('DM_GLSLC_CAPTURE') or os.path.join(os.path.dirname(os.path.abspath(romfs)), 'glslc_capture')
            names = sorted(f for f in os.listdir(cap) if f.endswith('.glslc')) if os.path.isdir(cap) else []
            if not names: print(f'[RED] the profile has shader_glslc_capture on, but there are no captured GLSLC outputs in {cap}: the shaders the game compiles at run time will have no translation', flush=True)
            for nm in names: found += glslc_shaders(open(os.path.join(cap, nm), 'rb').read(), f'/glslc_capture/{nm}')
        if NVN_CAPTURE:   # <version dir>/nvn_capture, or DM_NVN_CAPTURE: <key>.ctl / <key>.code pairs written by DM_NVN_SHDUMP on the Mac
            cap = os.environ.get('DM_NVN_CAPTURE') or os.path.join(os.path.dirname(os.path.abspath(romfs)), 'nvn_capture')
            found += nvn_captured(cap)
        if UE:   # Unreal Engine shader code archives decoded on the Mac (uepak.py): <version dir>/ue_shaders, or DM_UE_SHADERS
            ued = os.environ.get('DM_UE_SHADERS') or os.path.join(os.path.dirname(os.path.abspath(romfs)), 'ue_shaders')
            names = sorted(f for f in os.listdir(ued) if f.endswith('.ushaderbytecode')) if os.path.isdir(ued) else []
            if not names: red(f'the profile has shader_ue_decode on, but there are no decoded shader code archives in {ued} (the NSP script writes them)')
            for nm in names: found += ue_shaders(open(os.path.join(ued, nm), 'rb').read(), f'/ue_shaders/{nm}')
        results.append(('main', {skey(c, k): (w, s, c, k) for w, s, c, k in found}, var_pairs(found), {}))
    want = sources = None   # TARGETED: the RomFS files and map sources of the profile (targeted_inputs); only one version of the game is taken this way
    if targeted:
        if len(romfs_v) != 1: raise Untargeted('the split has more than one version of the game')
        want, sources = targeted_inputs(files)
    zdicts = {k: v for r in romfs_v for k, v in zs_dicts(r).items()}   # Tears of the Kingdom's zstd dictionaries (zs_dicts)
    keys = {}
    # First pass: every file; Unity bundles carry type trees, and the Shader trees are collected on the way. Second pass: Unity serialized files without type trees are scanned again with the borrowed trees
    J = int(os.environ.get('J', '8'))
    big = [j for p, r in files for j in (linkdata_jobs(p, r) or [])]   # Three Houses' 6.9 GB DATA1.bin: one job per range of entries, not one read of the whole file
    pak_jobs, paks = kpka_jobs(files)   # Monster Hunter Rise's PAKs: the newest copy of each path, in ranges of entries
    tr_jobs, trp = trpfs_jobs(files, sources=sources)   # Pokémon Legends: Z-A's Trinity packs (data.trpfs and its index data.trpfd), decoded by the game's own Oodle in the Mac host
    big += pak_jobs + tr_jobs
    files = [(p, r) for p, r in files if not linkdata_jobs(p, r) and p not in paks and p not in trp]
    if targeted: big, files = [j for j in big if j[1] in want], [f for f in files if f[1] in want]   # TARGETED: only the files that hold the profile's shaders
    results += pmap(J, scan_file, big + files, (common, {}, zdicts))
    trees, defer = {}, []
    for rel, uniq, pr, extra in results:
        if extra == 'defer': defer.append(rel)
        elif extra: trees.update(extra)
    if defer:
        byrel = {r: p for p, r in files}
        again = pmap(J, scan_file, [(byrel[r], r) for r in defer], (common, trees, zdicts))
        for rel, uniq, pr, extra in again:
            if extra == 'defer': red(f'{rel}: Unity serialized file without type trees, and no bundle has a Shader type tree of the same hash to borrow')
        results = [r for r in results if r[3] != 'defer'] + again
    per_src = collections.Counter(); pairs = set()
    for rel, uniq, pr, _ in results:
        pairs |= pr
        for key, v in uniq.items():
            if key in keys:
                if not same_shader(keys[key][2:4], v[2:4]): red(f'key {key} is the same but the control section or code area differs ({v[0]} / {keys[key][0]})')
                continue
            keys[key] = v; per_src[group(v[0])] += 1
    emit(keys, pairs, per_src, pkg, mapout, factsout, pairsout)

def emit(keys, pairs, per_src, pkg, mapout, factsout, pairsout, separable=None):
    """The package, map, facts and pair tables of the merged shaders (keys: {key: (where, stage, control, code)}); the scan's tail, shared with strict_ue_split. separable: None = the profile's shader_separable"""
    if SEPARABLE if separable is None else separable:
        sp, cover = separable_pairs(keys); pairs |= sp
        print(f'single-stage programs: every vertex shader is paired with a cover of {len(cover)} pixel shader(s) ({" ".join(cover)})')
    os.makedirs(pkg, exist_ok=True)
    for f in os.listdir(pkg):
        if f.endswith('.bin'): os.unlink(os.path.join(pkg, f))
    outs, cnt = {}, collections.Counter(); rows = []; facts = {}; stat = collections.Counter()   # the package is written as it is made, not held in memory whole
    for key in sorted(keys, key=lambda k: (group(keys[k][0]), keys[k][0], k)):   # the same input gives byte-identical output
        where, st, ctl, code = keys[key]
        name = f'{st}_{group(where)}.bin'
        rec = bytearray(b'BTCDBTCD' + bytes(0x30)); struct.pack_into('<2I', rec, 0x28, len(ctl), len(code)); rec += code + ctl
        if rec.find(CTL_MAGIC) != 0x38 + len(code): red(f'key {key}: the control magic appears in the code area, dmsh_build would split the record wrongly')
        if rec.count(b'BTCDBTCD') != 1: red(f'key {key}: the record separator appears inside the record')
        if name not in outs: outs[name] = open(os.path.join(pkg, name), 'wb')
        rows.append((name, cnt[name], STAGE_NAME[st], key, where)); cnt[name] += 1; outs[name].write(rec); stat[st] += 1
        if st == 'cs':
            x, y, z = struct.unpack_from('<3I', ctl, 0x748); sh = struct.unpack_from('<I', ctl, 0x754)[0]
            if not x * y * z: red(f'compute shader {key}: control +0x748 thread group is 0 ({where})')
            facts[key] = {'local': [x, y, z], 'shared': (sh + 15) // 16 * 16}
    for f in outs.values(): f.close()
    with open(mapout, 'w') as f:
        kinds = ' / '.join(k for k, hit in (('BNSH / BAHS', any('#BNSH@' in r[4] or '#BAHS@' in r[4] for r in rows)), ('Unity Shader', any('#var' in r[4] and '#BNSH@' not in r[4] and '#MSHD#' not in r[4] and '#SDF#' not in r[4] for r in rows)),
                                            ('MSHD', any('#MSHD#' in r[4] for r in rows)), ('GLSLC', any('#GLSLC@' in r[4] for r in rows)), ('RE Engine SDF', any('#SDF#' in r[4] for r in rows)),
                                            ('Unreal Engine shader code archives', any('#UE' in r[4] for r in rows))) if hit)
        f.write(f'# kind: evidence  {NOTE} ({kinds} in RomFS + main) → control section + code area keys (dm/gfx/tools/shader_split.py)\n')
        f.write('# column 5 records where each key first appears; this game has no PC version to pair with\n')
        f.write('package\tindex\tstage\tdm_ctl_sha16\tsource\n')
        for r in rows: f.write('\t'.join(map(str, r)) + '\n')
    # Hand-written facts the machine code cannot give (the profile's shader_facts_manual.tsv, same row format) are merged over the generated ones, so the table stays reproducible
    manual = GAME.table('shader_facts_manual.tsv')
    if os.path.exists(manual):
        for ln in open(manual):
            if ln.strip() and not ln.startswith('#'): k, v = ln.rstrip('\n').split('\t', 1); facts[k] = {**facts.get(k, {}), **json.loads(v)}
    with open(factsout, 'w') as f:
        f.write('# Answer table for translation queries (generated by dm/gfx/tools/shader_split.py, do not edit): key <TAB> fact JSON. This game has no PC version to pair with: only the thread group / shared memory of compute shaders (taken from the control section); other queries get the translator defaults\n')
        for k in sorted(facts): f.write(k + '\t' + json.dumps(facts[k], sort_keys=True, separators=(',', ':')) + '\n')
    # Hand-written vertex / pixel pairs (the profile's shader_pairs_manual.tsv, same row format) for shaders stored without the variations that give pairs (Metro 2033 Redux's bare shaders.nx):
    # the host's pipeline red line prints the row when a pixel shader reads an output its vertex shader does not write (dmsh_build.py vs_pad then pads it)
    manual = GAME.table('shader_pairs_manual.tsv')
    if pairsout and os.path.exists(manual):
        for ln in open(manual):
            if ln.strip() and not ln.startswith('#'): a, b = ln.split()[:2]; pairs.add((a, b))
    if pairsout:
        with open(pairsout, 'w') as f:
            f.write('# kind: evidence  vertex / pixel shader pairs within BNSH variations (generated by dm/gfx/tools/shader_split.py, do not edit): vertex key <TAB> pixel key\n')
            for a, b in sorted(pairs): f.write(f'{a}\t{b}\n')
    print(f'shaders: {len(rows)} (' + ', '.join(f'{STAGE_NAME[s]} {n}' for s, n in sorted(stat.items())) + '); sources ' + ', '.join(f'{g} {n}' for g, n in per_src.most_common()) + f'; compute shader answers {len(facts)} rows' + (f'; variation pairs {len(pairs)}' if pairsout else ''))

if __name__ == '__main__': main()
