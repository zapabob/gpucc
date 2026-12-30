# gpucc Phase 1 詳細設計書：Windows ネイティブ移植・Win64 ABI・COFF `.obj` 出力

- **作成日**: 2026-12-30
- **作成者**: Antigravity
- **対象リポジトリ**: `C:\Dev\gpucc` (`https://github.com/zapabob/gpucc`, base `master`)
- **適用基準**: `milspec-codex-standard`（MIL-STD-498 / MIL-HDBK-61A / MIL-STD-882E / NASA JPL Power of 10）、`SOP-Implementation-Start-Gate`、`SOP-CPP`、`SOP-C`
- **前提注記**: 事前読込指定ファイル `C:\Users\downl\_docs\prompts\CLAUDE-FABLE-5.md` は本PC上に未存在のため、より厳格な PC 共通ベースラインを適用した。本ドキュメントは設計フェーズの成果物であり、既存ソースコードへの変更は未実施である。

---

## 1. 目的と全体ロードマップ上の位置づけ

`zapabob/gpucc` を Windows 上で C / C++ / CUDA カーネルをコンパイル可能な GPU コンパイラへ段階的に拡張するにあたり、**Phase 1** では以下の基盤を確立する。

| Phase | スコープ | 主な成果物 |
| --- | --- | --- |
| **Phase 1（本設計）** | **Windows ホスト移植 + Win64 ABI + COFF `.obj` 出力** | `gpucc.exe`（MSVC + CUDA 13.5 ビルド）、`src/gpu_coff.cuh`、Win64 ABI 対応コード生成、`link.exe` 連携 |
| Phase 2（次期） | CUDA カーネル（`.cu` → PTX）GPU コンパイル | `__global__`/`__device__`/`__shared__` パース、`src/gpu_ptx_emit.cuh`、`sm_86`/`sm_120` PTX 生成 |
| Phase 3（将来） | 実戦的 C++ サブセット対応 | `namespace`・クラスメソッド・参照・オーバーロード・名前マングリング・基本テンプレート実体化 |

---

## 2. 要件一覧（トレーサビリティ基準）

| 要件 ID | 要件内容 | 受入基準 |
| --- | --- | --- |
| **REQ-W1-01** | **Windows ホストビルド**: `gpucc.exe` を Windows 11 x64 + MSVC 19.44 + CUDA 13.5 + CMake/Ninja で警告・エラーなくビルドできること | `cmake --preset win-cuda` および `cmake --build` が終了コード 0 で `gpucc.exe` を生成 |
| **REQ-W1-02** | **既存 Linux パスの非破壊**: 既存の Linux / SysV AMD64 / ELF64 パスを破壊せず、ビルド時・実行時フラグで共存すること | Linux 向け ELF64 出力および SysV ABI コードパスが `CF_TARGET_WIN64` 無効時に無変更で維持されること |
| **REQ-W1-03** | **LLP64 型レイアウト**: Win64 ターゲット時に `long` / `unsigned long` を 4 バイト（LLP64）として型レイアウト・演算を行うこと | `sizeof(long) == 4`, `sizeof(long long) == 8`, `sizeof(void*) == 8` が全単体テストで一致 |
| **REQ-W1-04** | **Microsoft x64 ABI 準拠**: 引数レジスタ・32B シャドウスペース・callee-saved・`sret`・`va_list`・16B スタック整列を満たすこと | MSVC コンパイル済み関数と `gpucc.exe` 生成関数の相互呼び出し（C99 torture 含む）が全件合格 |
| **REQ-W1-05** | **GPU 並列 COFF `.obj` 出力**: `src/gpu_coff.cuh` により AMD64 COFF `.obj` を GPU VRAM 上で並列生成し、`link.exe` / `lld-link` でリンク可能であること | `dumpbin /ALL` で不正ヘッダ・不正リロケーション 0 件、`link.exe` により実行可能 `.exe` を生成・実行成功 |
| **REQ-W1-06** | **実戦 C99 モジュール検証**: `tests/c99_torture.c` および Strata の純 C モジュール（`zstd-dec` 等）を GPU コンパイルし、MSVC ビルド結果と出力一致すること | テスト終了コード 0、出力ビット一致 |

---

## 3. 現状コードベース監査結果（POSIX 依存・ABI 仮定）

`C:\Dev\gpucc\src`（全 21 ファイル）を監査した結果、**GPU カーネル側（`.cuh`）には POSIX 依存がゼロ**であり、OS 依存はホスト側 5 ファイルに局所化されていることを確認した。

### 3.1 POSIX 依存ファイル一覧（5 ファイル）

| ファイル | 行数 | 主な POSIX / Linux 依存 | Windows 置換方針（`src/platform_win32.hpp` へ集約） |
| --- | ---: | --- | --- |
| `src/compiler_api.hpp` | 211 | `<fcntl.h>`, `<unistd.h>`, `<sys/uio.h>`, `open`, `writev`, `close` | Win32 `CreateFileA` / `WriteFile`（連続バッファ一括書き出し）へ抽象化 |
| `src/host_vfs.hpp` | 2,152 | `<dirent.h>`, `<sys/stat.h>`, `opendir`, `readdir`, `open`/`read` | `FindFirstFileA`/`FindNextFileA`、`_stat64`、`CreateFileA` へ抽象化。パス区切り `\` → `/` 正規化 |
| `src/main.cu` | 1,360 | `mmap`/`munmap`, `AF_UNIX` ソケット, `fork`/`execv`/`waitpid`, `SYS_memfd_create` | `VirtualAlloc`/`VirtualFree`（または `cudaMallocHost`）、リンク起動は `CreateProcessA`（`link.exe` / `lld-link`）。Daemon モードは Phase 1 後半で Named Pipe（`\\.\pipe\gpucc-*`）対応、初期は `--no-daemon` 直接実行を既定化 |
| `src/host_asm_emit.hpp` | 1,208 | `posix_spawn("/usr/bin/as")`, `/dev/shm`, `waitpid` | Phase 1 では純 C パス（Mini-GAS 不要）を先行対象とし、インライン ASM フォールバックは `llvm-mc` / `clang -c` への `CreateProcessA` + パイプ接続に抽象化 |
| `src/gpucc_client.c` | 268 | `AF_UNIX` クライアント | Named Pipe クライアント（`CreateFileA` + `TransactNamedPipe`）へ対応（Phase 1b） |

### 3.2 コンパイラ構文の MSVC 互換対応

- `src/gpu_elf.cuh` 等の `struct __attribute__((packed))` は MSVC ホストコンパイラでエラーになるため、`src/common.cuh` に以下を導入する：
  ```cpp
  #ifdef _MSC_VER
  #  define GPUCC_PACKED_BEGIN __pragma(pack(push, 1))
  #  define GPUCC_PACKED_END   __pragma(pack(pop))
  #  define GPUCC_PACKED_ATTR
  #else
  #  define GPUCC_PACKED_BEGIN
  #  define GPUCC_PACKED_END
  #  define GPUCC_PACKED_ATTR  __attribute__((packed))
  #endif
  ```
- `Makefile`（GNU Make / `gcc` / `-mavx2`）に加え、Windows 用の **`CMakeLists.txt`**（`CMAKE_CUDA_ARCHITECTURES` 既定 `86;120`、MSVC `/O2 /arch:AVX2 /Zc:preprocessor`、CUDA 13.5 `-std=c++17`）を追加する。

---

## 4. Win64 ABI（Microsoft x64）対応設計

`compile_flags` にターゲットフラグ **`CF_TARGET_WIN64`**（例: `1u << 16`）を追加し、`gpu_types.cuh` / `gpu_decl_pass.cuh` / `gpu_func_codegen.cuh` / `gpu_ir.cuh` / `arch_d.cu` 間で一貫して伝搬させる。

### 4.1 SysV AMD64 vs Microsoft x64 差分マトリクス

| 項目 | 現行（SysV AMD64） | Phase 1 追加（Microsoft x64 / `CF_TARGET_WIN64`） | 変更対象ファイル |
| --- | --- | --- | --- |
| **データモデル** | LP64（`long` = 8B） | **LLP64（`long` = 4B、`long long` = 8B）** | `gpu_types.cuh`, `gpu_decl_pass.cuh`, `gpu_preprocess.cuh`（事前定義マクロ `_WIN64`, `_M_X64`, `__LLP64__`） |
| **整数引数レジスタ** | 6本：`RDI, RSI, RDX, RCX, R8, R9` | **4本：`RCX, RDX, R8, R9`** | `gpu_func_codegen.cuh`, `arch_d.cu` |
| **浮動小数引数レジスタ** | 8本：`XMM0..XMM7`（整数と独立カウント） | **4本：`XMM0..XMM3`（整数と共通の引数スロット 0..3 を消費）** | `gpu_func_codegen.cuh` |
| **可変長引数時の浮動小数** | `AL` に XMM 引数個数を設定 | **スロット 0..3 の浮動小数引数は対応する整数レジスタ（`RCX..R9`）にも複製コピー** | `gpu_func_codegen.cuh` |
| **シャドウスペース** | なし（Red Zone 128B） | **全 `call` 前に 32 バイト予約（`[RSP+0..31]`）必須**、Red Zone なし | `gpu_func_codegen.cuh`, `gpu_ir.cuh`, `arch_d.cu` |
| **Callee-Saved レジスタ** | `RBX, RBP, R12..R15`（5本 + RBP） | **`RBX, RBP, RDI, RSI, R12..R15`（7本 + RBP）＋ `XMM6..XMM15`** | `gpu_ir.cuh`（`used_callee_mask` を `uint16_t` 化）, `arch_d.cu` |
| **構造体渡し／返却** | ≤16B を2レジスタ分割渡し・返却 | **1/2/4/8B のみ値渡し・`RAX` 返却。それ以外は隠れポインタ渡し、`sret` 隠れ第1引数は `RCX`（戻り時 `RAX` にも返却）** | `gpu_func_codegen.cuh`, `gpu_decl_pass.cuh` |
| **第5引数以降の位置** | `[RBP+16]`（7番目〜） | **`[RBP+48]`**（`[RBP+0]`=旧RBP、`[RBP+8]`=戻り番地、`[RBP+16..47]`=32Bホームスペース、`[RBP+48]`=第5引数） | `gpu_func_codegen.cuh` |
| **`va_list` 表現** | 24B 構造体（`__va_list_tag`） | **単純 `char*`**（ホームスペース `[RBP+16]` に `RCX,RDX,R8,R9` を退避し 8B 単位で加算） | `gpu_func_codegen.cuh`, `include/stdarg.h` |
| **4KB 超スタック確保** | `sub rsp, N` のみ | `N >= 4096` の場合は `__chkstk` 呼び出し（`mov eax, N; call __chkstk; sub rsp, rax`） | `gpu_ir.cuh`, `arch_d.cu` |

### 4.2 `gpu_ir.cuh` の最小拡張

- `used_callee_mask` を `uint8_t` → `uint16_t` に拡張し、bit 5 = `RDI`、bit 6 = `RSI` を割り当てる（Phase 1 のスカラーコード生成で `XMM6..XMM15` を使わない方針とすれば、XMM 保存コードは最小限で済む。使用する場合は bit 8..15 で追跡）。
- `IR_PROLOGUE_SUB_RSP` パッチ時に、`CF_TARGET_WIN64` であれば：
  1. 呼び出し先がある関数（非リーフ関数）のフレーム末尾に最低 **32 バイトのシャドウスペース** + 最大スタック引数領域を確保し、16 バイト整列を保証する。
  2. 総確保サイズ `>= 4096` の場合、`__chkstk` リロケーション付き呼び出しを自動挿入する。

---

## 5. GPU 並列 COFF `.obj` エミッタ設計（`src/gpu_coff.cuh`）

既存の `src/gpu_elf.cuh`（3ステージ GPU 並列構成）と対になる **`src/gpu_coff.cuh`** を新規作成する。

### 5.1 出力バイナリ構造（Microsoft PE/COFF AMD64）

```text
+------------------------------------------+  offset 0
| IMAGE_FILE_HEADER (20 B)                 |  Machine = 0x8664 (AMD64)
+------------------------------------------+
| IMAGE_SECTION_HEADER[N] (40 B * N)       |  .text, .rdata, .data, .bss, [custom...]
+------------------------------------------+
| Section Raw Data (.text, .rdata, .data)  |  16B aligned per section/function
+------------------------------------------+
| Section Relocations (IMAGE_RELOCATION)   |  10 B * reloc_cnt (per section)
+------------------------------------------+
| COFF Symbol Table (IMAGE_SYMBOL)         |  18 B * sym_cnt
+------------------------------------------+
| COFF String Table                        |  [uint32_t total_size] + null-terminated names (>8B)
+------------------------------------------+
```

### 5.2 ELF64（RELA）→ COFF（REL）リロケーション変換規則

COFF の `IMAGE_RELOCATION`（10 バイト: `VirtualAddress`, `SymbolTableIndex`, `Type`）は **外部 `r_addend` フィールドを持たない**。そのため、Stage 2B（`k_coff_emit_funcs`）および Stage 2A（`k_coff_emit_tus`）で **セクション内のパッチ対象位置（32bit/64bit フィールド）に addend を直接書き込む（インライン加算）** 必要がある。

| 内部 Reloc 種別（`gpu_x86_enc.cuh`） | COFF Type 定数 | 値 | インラインパッチ（セクション内書き込み値） |
| --- | --- | --- | --- |
| `R_X86_64_PC32` / `R_X86_64_PLT32` | `IMAGE_REL_AMD64_REL32` | `0x0004` | `int32_t(rr.addend + 4)`（※ELF の `-4` 基準と COFF の「リロケーション直後基準」の差 +4 を吸収） |
| `R_X86_64_64` | `IMAGE_REL_AMD64_ADDR64` | `0x0001` | `int64_t(rr.addend)` |
| `R_X86_64_32` / `R_X86_64_32S` | `IMAGE_REL_AMD64_ADDR32` | `0x0002` | `int32_t(rr.addend)` |
| `R_X86_64_GOTPCREL` | `IMAGE_REL_AMD64_REL32` | `0x0004` | Win64 では小モデル RIP 相対直接参照（`lea`/`mov`）または `__imp_<sym>` 参照へ変換 |

- **セクション超過対策**: リロケーション数が `>= 65535` の場合は `IMAGE_SCN_LNK_NRELOC_OVFL` (`0x01000000`) フラグを立て、先頭 `IMAGE_RELOCATION.VirtualAddress` に実件数を格納する（巨大な単一 TU 対策）。
- **シンボル名長**: 8 バイト以下は `IMAGE_SYMBOL.N.ShortName` に直書き、9 バイト以上は `Zeros = 0`, `Offset = strtab_off` とする。
- **セクションシンボル**: `.text` / `.rdata` / `.data` / `.bss` 各セクションにつき `StorageClass = IMAGE_SYM_CLASS_STATIC (3)` のセクションシンボル + 補助シンボル（18B）を出力し、`REL_RODATA` / `REL_DATA` / `REL_BSS` からのオフセット参照はインライン addend に `rr.target_id + rr.addend` を書き込む。
- **外部シンボル / 関数シンボル**:
  - 定義済みグローバル関数: `StorageClass = IMAGE_SYM_CLASS_EXTERNAL (2)`, `Type = 0x20 (DT_FUNCTION)`
  - 定義済み static 関数: `StorageClass = IMAGE_SYM_CLASS_STATIC (3)`, `Type = 0x20`
  - 外部未定義シンボル: `SectionNumber = 0 (IMAGE_SYM_UNDEFINED)`, `StorageClass = IMAGE_SYM_CLASS_EXTERNAL (2)`

### 5.3 3 ステージ GPU 並列カーネル構成

`gpu_elf.cuh` の 256-thread/TU + 1-warp-per-function 設計をそのまま踏襲する：
1. `k_coff_layout_tus<<<num_tus, 256>>>`: 各セクションサイズ・リロケーション数・シンボル数・String Table サイズをブロック prefix sum で集計し、`CoffOutputDesc` に確定オフセットを記録。
2. `k_coff_emit_tus<<<num_tus, 256>>>`: `IMAGE_FILE_HEADER`、`IMAGE_SECTION_HEADER`、`.rdata`/`.data`（インライン addend パッチ済み）、データリロケーション、`IMAGE_SYMBOL` テーブル、String Table を並列出力。
3. `k_coff_emit_funcs<<<(num_jobs + 3) / 4, 128>>>`: 各関数の機械語コピーと同時に `.text` 内リロケーション位置へインライン addend を書き込み、`IMAGE_RELOCATION` 配列を出力。

---

## 6. 実装ステップと検証計画

### 6.1 実装順序（最小・可逆な段階的マイルストーン）

1. **Step 1A（ビルド基盤・Win32 抽象化）**
   - `src/platform_win32.hpp` と `CMakeLists.txt` を追加し、`common.cuh` に `GPUCC_PACKED_*` を導入。
   - `compiler_api.hpp`, `host_vfs.hpp`, `main.cu`, `host_asm_emit.hpp` の POSIX 呼び出しを `#ifdef _WIN32` で抽象化。
   - **確認**: MSVC + CUDA 13.5 で `gpucc.exe` がリンク完了し、`gpucc.exe --help` が動作すること。
2. **Step 1B（COFF `.obj` エミッタ最小疎通）**
   - `src/gpu_coff.cuh` を実装し、`--target=win64`（Windows 既定）で `int main(void) { return 42; }` を `.obj` 出力。
   - **確認**: `dumpbin /ALL` エラー 0、`link.exe /SUBSYSTEM:CONSOLE /ENTRY:mainCRTStartup`（または CRT リンク）で `.exe` 化し、終了コード 42 を確認。
3. **Step 1C（Win64 ABI・LLP64・`__chkstk`・`sret`・`va_list`）**
   - `CF_TARGET_WIN64` の型幅・引数スロット・シャドウスペース・callee-saved（`RDI`/`RSI`）・`sret`・`va_list` を実装。
   - **確認**:
     - MSVC 側関数 ↔ `gpucc.exe` 側関数の相互呼び出しテスト（整数 1〜8 引数、浮動小数混在、構造体 4B/8B/16B/32B 渡し・返却、`printf` 可変長引数、8KB ローカル配列の `__chkstk`）。
     - `tests/c99_torture.c` の Windows 実行合格。
4. **Step 1D（実戦 C モジュール検証＆ベンチマーク）**
   - Strata の `engine/third_party/zstd-dec`（純 C）および SQLite amalgamation を `gpucc.exe` で `.obj` 生成し、`cl.exe` 生成物と実行結果をビット一致検証。

### 6.2 検証コマンド一覧（実装時に実行）

```powershell
# 1. Windows ビルド
cmake -S C:\Dev\gpucc -B C:\Dev\gpucc\build-win -G Ninja -DCMAKE_CUDA_ARCHITECTURES="86;120"
cmake --build C:\Dev\gpucc\build-win --config Release

# 2. COFF 構造検証
dumpbin /HEADERS /RELOCATIONS /SYMBOLS C:\Dev\gpucc\build-win\test_min.obj

# 3. C99 torture 実行検証
C:\Dev\gpucc\build-win\gpucc.exe C:\Dev\gpucc\tests\c99_torture.c -o C:\Dev\gpucc\build-win\test_c99.exe
C:\Dev\gpucc\build-win\test_c99.exe
```

---

## 7. 残留リスクと制約（Phase 1 スコープ外）

1. **SEH / `.pdata` / `.xdata`（構造化例外処理テーブル）**: Phase 1 の C99 実行には通常不要だが、Win64 ABI 厳密準拠（スタックアンワインド・デバッガのスタックトレース・将来の C++ 例外）には関数ごとの `RUNTIME_FUNCTION` + `UNWIND_INFO` 出力が必要。Phase 1 後半または Phase 3 で追加する。
2. **MSVC 標準ヘッダ（Windows SDK / UCRT）の拡張構文**: `windows.h` 等は `__declspec(dllimport)`, `__forceinline`, `__int64`, `#pragma pack` 等の MSVC 独自拡張を多用する。Phase 1 ではまず `include/` 同梱ヘッダ＋最小 UCRT（`stdio.h` / `stdlib.h` / `stdint.h`）から対応し、段階的に MSVC 拡張を拡充する。
3. **インラインアセンブリ（AT&T vs Intel / MASM）**: Linux カーネル向け GAS インライン ASM パスは Phase 1 の対象外とする。
4. **CUDA カーネル（`.cu` → PTX）および C++**: それぞれ Phase 2・Phase 3 で独立した検証ゲートを設けて実装する。
