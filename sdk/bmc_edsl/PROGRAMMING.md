# `bmc_edsl` Programmer's Guide

A high-level guide to writing DSP segments in the `bmc_edsl` Rust eDSL (`src/edsl.rs`).

---

## 1. Minimal File Boilerplate

A DSP kernel is a normal Rust function returning a `Kernel` built inside `build_kernel`:

```rust
use bmc_edsl::prelude::*;

pub fn my_gain() -> Kernel {
    build_kernel("my_gain", |k| {
        // 1. Declare I/O, parameter, and state slots
        let in_l  = k.slot(0x2030);
        let out_l = k.slot(0x2032);
        let gain  = k.slot(0xc1f4);

        // 2. Describe sample-rate DSP math (builds an SSA graph at runtime)
        let y = (in_l.get() * gain.get()).round();

        // 3. Store outputs / updated state
        out_l.set(y);
    })
}
```

To compile and test a new kernel:
1. Place it in `mc-1r1/dsp/` (or a crate depending on `bmc_edsl`), referencing it directly via `#[path = "..."]` or registering it in `mc-1r1/dsp-build/src/main.rs` (`TARGETS` / `PROGRAM_TARGETS`, which carries a per-target `default_prg_base` overrideable with `--prg-base`).
2. Wire a test in `tests/end_to_end.rs` (`export_kernel` / `export_bundles` → `sched/cpsat_sched.py` or `sched/link_program.py` → `sched/emit_asm.py`), or run it on the host interpreter via `bmc_edsl::interp::run_kernel` / `Interpreter::step_program`.

---

## 2. Slots vs. Poked Immediates

| Concept | Where It Lives | DSP Access | ARM Host Access | When to Use |
|---|---|---|---|---|
| **Slot** (`Slot`, `Ring`) | Data memory banks (`DT0`, `DT1`, `IOMD`, `MXM`, `DPC`, `ENV`) | Read & write via `ld` / `st` (costs a `T` slot, bank port, and register) | `DPC` (Bank 5) & `ENV` (Bank 6) are ARM-writable; `DT0`/`DT1` (Banks 0/1) are **ARM read-only** | Persistent state (`DT0`), audio I/O (`DT1`/`MXM`/`IOMD`), and live ARM-updated parameters (`DPC`/`ENV`) |
| **Poked Immediate** (`Poked`) | Inline `#raw` constant inside **PRG RAM** instruction words | Read-only inline operand (zero `ld` cost, zero register pressure) | ARM patches PRG halfwords in-place using the `PokedImm` relocation table (`16`/`24`/`32`-bit BMC RAW) | Filter/polynomial/mix coefficients that are constant per sample but rewritten by ARM on patch/FX changes |

---

## 3. Developer-Visible API Reference (`src/edsl.rs`)

### Kernel Entry & Storage Declarations (`KernelBuilder`)
Symbolic allocation functions require `1 <= N <= 65535` and are resolved to disjoint bank addresses by `System::link()`.

| Function | Description | Constraints / Nuances |
|---|---|---|
| `build_kernel(name, f)` | Build and return a complete SSA `Kernel` from the closure `f(&mut KernelBuilder)`. | Panics if nested inside another `build_kernel` call; `Sig` handles cannot escape. |
| `k.slot(flat_addr)` | Bind a `Slot` to a fixed 16-bit DSP flat address (`bank<<13 \| offset`). | Use for 1:1 stock segment ports or fixed hardware endpoints (`0x0080`, `0x2030`, `0x6020`, `0xa000`, `0xc1f4`). |
| `k.bank0_ring(addrs)` | Bind a `Ring<N>` to `N` fixed Bank-0 (`DT0`) addresses. | Bank 0 hardware auto-shifts addresses by `+1` every 44.1 kHz sample tick. |
| `k.state(name)` | Declare 1 relocatable persistent state `Slot`. | Resolved by `System::link()`. |
| `k.state_array::<N>(name)` | Declare `N` contiguous relocatable persistent state `Slot`s. | `1 <= N <= 65535`. |
| `k.state_ring::<N>(name)` | Declare a relocatable `Ring<N>` in ring-shifted Bank-0 state memory. | `1 <= N <= 65535`; auto-shifts `+1` per sample. |
| `k.param(name)` | Declare 1 relocatable live parameter `Slot` (`DPC` / `ENV`). | ARM-writable at runtime. |
| `k.scratch(name)` | Declare 1 relocatable temporary scratch `Slot`. | For intra-frame scratch; not guaranteed across unrelated kernels. |
| `k.table::<N>(name)` | Declare `N` contiguous relocatable lookup-table `Slot`s. | `1 <= N <= 65535`. |
| `k.bus_in::<N>(name)` | Declare `N` relocatable input bus `Slot`s (e.g. stereo `N = 2`). | Bound by `System::add_instance` / `add_pair_instances`. |
| `k.bus_out::<N>(name)` | Declare `N` relocatable output bus `Slot`s. | Bound by `System::add_instance` / `add_pair_instances`. |
| `k.io_in(name)` | Shorthand for a single-channel `BusIn` input `Slot` (`bus_in::<1>(name)[0]`). | — |
| `k.io_out(name, val)` | Shorthand writing `val` to a single-channel `BusOut` `Slot`. | — |
| `k.eval(v)` | Eagerly evaluate `v` into a `Sig` (`StmtOp::Eval`, zero extra IR ops). | Prevents lazy `Sig` trees from piling up live intermediates across register-accumulating loops (eliminated all 26 Stage-B spills in `k42_dsp5::emit_mix_loop`). |
| `k.eval_stereo(s)` | Eagerly evaluate both lanes of a `StereoSig` (`StmtOp::Eval`). | Stereo counterpart to `k.eval(v)`. |

### Slot & Ring Access (`Slot`, `Ring<N>`)

| Function | Description | Constraints / Nuances |
|---|---|---|
| `slot.mem_ref()` | Return the underlying `MemRef` (fixed or symbolic) of a `Slot`. | — |
| `slot.get()` | Load the current value of `slot` into a `Sig`. | Respects per-bank read limits (`<= 2`/cycle on Banks `0/1/3/6`, `<= 1`/cycle on Bank `5` `DPC`). |
| `slot.set(v)` | Store `v` into `slot`. | Respects per-bank write limits (`<= 2`/cycle); same-bundle `ALU \| st` stores the pre-instruction register value. |
| `slot.set_if(cond, v)` | Conditionally store `v` into `slot` when `cond` is true. | Lowers to a `cond`-unit skip mask; `cond` must come from a prior comparison. |
| `ring.tap(idx)` | Load element `idx` (`0..N`) from the delay ring. | Panics if `idx >= N`. |
| `ring.push(v)` | Write `v` into the ring head (`refs[0]`). | Hardware shifts Bank 0 by `+1` between samples. |
| `ring.push_if(cond, v)` | Conditionally write `v` into the ring head when `cond` is true. | Lowers to a `cond`-unit skip mask. |

### Constants, Immediates & Runtime-Poked Immediates
Plain `f64` literals convert automatically via `IntoSig`. BMC RAW format represents values in `[-16.0, +16.0)` across 4 exponent bands (`e = 0..3`).

| Function | Description | Constraints / Nuances |
|---|---|---|
| `imm16(v)` | Create a 16-bit BMC RAW immediate `Sig` nearest to `v`. | Truncates low 16 bits of 32-bit RAW; lowest precision, smallest encoding. |
| `imm24(v)` | Create a 24-bit BMC RAW immediate `Sig` nearest to `v`. | Truncates low 8 bits of 32-bit RAW. |
| `imm32(v)` | Create a full 32-bit BMC RAW immediate `Sig` nearest to `v`. | Largest encoding (4 extra bytes in bundle); cannot co-issue if bundle slot bytes overflow. |
| `word(raw)` | Create an exact 32-bit BMC RAW immediate from raw bit pattern `raw: u32`. | Preserves non-canonical ROM encodings. |
| `k.poked16(name, default)` | Declare a 16-bit runtime-poked immediate in PRG RAM. | Read-only to DSP; ARM patches PRG RAM via `PokedImm` relocation. |
| `k.poked24(name, default)` | Declare a 24-bit runtime-poked immediate in PRG RAM. | Read-only to DSP; ARM patches PRG RAM via `PokedImm` relocation. |
| `k.poked32(name, default)` | Declare a 32-bit runtime-poked immediate in PRG RAM. | Read-only to DSP; ARM patches PRG RAM via `PokedImm` relocation. |
| `k.poked(name, width, default, off)` | Declare a runtime-poked immediate with explicit `ImmWidth` and optional `stock_word_offset`. | Used when matching/lifting stock relocation offsets. |

### Arithmetic & Multiply-Accumulate (`Sig`, `mac`, `mac_half`)
`Sig` implements `+`, `-`, `*`, and unary `-` (also with `f64`, `DspWord`, `Poked`), and intentionally omits `PartialEq`/`Eq` so `a == b` fails at compile time.

| Function | Description | Constraints / Nuances |
|---|---|---|
| `sig.round()` | Quantization/fusion barrier forcing writeback rounding before downstream ops. | Prevents adjacent `+`/`*` from fusing into a wider Q63.64 MAC tree. Use explicitly for strict 1:1 stock matching; when `ExportConfig::legalize_unmatched_mac` is `true` (default), unmatched fused `w - p1 + p2` MACs auto-split into two legal steps so natural math compiles cleanly. |
| `mac(p1, neg_p1, w, p2)` | Explicit MAC expression computing `(±p1 + w + p2)`. | Escape hatch when automatic fusion doesn't pick the desired MAC shape. |
| `mac_half(p1, neg_p1, w, p2)` | Explicit halved MAC expression computing `(±p1 + w + p2) * 0.5`. | Uses `D >= 8` `/2` product bus; currently requires `p2` (`op1 >= 4`) on hardware. |

### Unit B: Bounds, Shifts, Bitwise & Waveshaping (`Sig`)

| Function | Description | Constraints / Nuances |
|---|---|---|
| `sig.abs()` | Compute absolute value `\|sig\|`. | Lowers to `ph_abs` (1 cycle). |
| `sig.min(y)` | Compute minimum `min(sig, y)`. | `y` can be `Sig`, `f64`, or `Poked`. |
| `sig.max(y)` | Compute maximum `max(sig, y)`. | Automatically fuses `sig.abs().max(y)` into 1-cycle `absy`/`absyi` (`max(\|x\|, y)`). |
| `sig.clamp(lo, hi)` | Clamp `sig` to `[lo, hi]` via `max(lo).min(hi)`. | 2 ops (`max` + `min`); use `clamp_unit()` for `[-1, 1]` in 1 op. |
| `sig.shl(n)` | Scale `sig` by `2^n` (left shift). | Hardware shift range `0..=15`. |
| `sig.shr(n)` | Scale `sig` by `2^-n` (right shift). | Hardware shift range `0..=15`. |
| `sig.ldexp(exp)` | Scale `sig` by `2^trunc(exp)` using a runtime `Sig` exponent. | Exponent is truncated to integer. |
| `sig.bit_and(y)` | Bitwise AND of raw 32-bit BMC words (`sig & y`). | Operates on raw 32-bit representation, not IEEE-754. |
| `sig.bit_andn(y)` | Bitwise AND-NOT (`sig & !y`). | Operates on raw 32-bit representation. |
| `sig.bit_or(y)` | Bitwise OR (`sig \| y`). | Operates on raw 32-bit representation. |
| `sig.bit_orn(y)` | Bitwise OR-NOT (`sig \| !y`). | Operates on raw 32-bit representation. |
| `sig.bit_xor(y)` | Bitwise XOR (`sig ^ y`). | Operates on raw 32-bit representation. |
| `sig.bit_xnor(y)` | Bitwise XNOR (`!(sig ^ y)`). | Operates on raw 32-bit representation. |
| `sig.bic(y)` | Bit-clear / immediate-passthrough (`bic` hardware op). | Often used in stock code to load/mask constants. |
| `sig.clamp_unit()` | Phase-domain unit clamp `clamp(sig, -1.0, 1.0)` (`ph_clamp`). | 1 cycle; use instead of `.clamp(-1.0, 1.0)`. |
| `sig.wrap()` | Phase-domain sawtooth wrap into `[-1.0, 1.0)` (`ph_wrap`). | 1 cycle. |
| `sig.tri()` | Phase-domain triangle fold (`ph_tri`). | 1 cycle. |
| `sig.mod2()` | Phase-domain modulo-2 (`ph_mod2`). | 1 cycle. |
| `sig.floor()` | Round `sig` toward `-infinity` (`floor`). | 1 cycle. |
| `sig.ceil()` | Round `sig` toward `+infinity` (`ceil`). | 1 cycle. |
| `sig.sign()` | Extract sign of `sig` (`sign`). | 1 cycle. |
| `sig.frac()` | Fractional part via Unit-B `f4` (`frac`). | 1 cycle. |
| `sig.floor_q14()` | Q14 floor via Unit-B `f4` (`floor_q14`). | 1 cycle. |

### Index Registers (`h4..h7`), Indexed & Indirect Transfers (`KernelBuilder`)

| Function | Description | Constraints / Nuances |
|---|---|---|
| `k.set_hreg(hreg, val)` | Load `val` into hidden index register `H4..H7` (`hset`). | Stride is `0x0004_0000` per word slot. Cannot co-issue with `setflags` or `f5`/`f6(Y>=8)` (H-pipe mutex). |
| `k.load_indexed(bank, hreg, offset)` | Load `bank[hreg + offset]` (6-bit offset). | Bank 0/1 (`0x20..0x2f` / `0x60..0x6f`), Bank 2 (`ldb2_8a`), Bank 4 (`ldb4idx_h4`), Bank 5 (`ldb5`/`ldb5h7`), Bank 6 (`ldb6idx_h7`). |
| `k.load_indexed_post_inc(bank, hreg, offset)` | Load `bank[hreg + offset]` and post-increment `hreg += 1`. | Bank 0/1 `0x30..0x3f` / `0x70..0x7f` (incl. `ldb1_70`). |
| `k.load_indexed10(bank, hreg, offset)` / `load_indexed_post_inc10(...)` | 10-bit offset indexed load (`ldf` on Bank 5). | On DSP5, `ldf`/`stf` compute full 11-bit `(h + imm10) & 0x7ff` (Law 33 — no 10-bit wrap). |
| `k.store_indexed(bank, hreg, offset, val)` | Store `val` to `bank[hreg + offset]` (6-bit offset). | Includes `stb5`/`stb5h7` (`mode = 222/223`, `R >= 8`). |
| `k.store_indexed_post_inc(bank, hreg, offset, val)` | Store `val` to `bank[hreg + offset]` and post-increment `hreg += 1`. | Includes `stb2_8c` and Bank 0/1 `0x30..0x3f` / `0x70..0x7f` (incl. `stb1_70`). |
| `k.store_indexed10(bank, hreg, offset, val)` / `store_indexed_post_inc10(...)` | 10-bit offset indexed store (`stf` on Bank 5). | Full 11-bit `(h + imm10) & 0x7ff` on DSP5 (Law 33). |
| `k.store_indexed_if(cond, bank, hreg, offset, val)` / `store_indexed_post_inc_if(...)` | Predicated indexed store (`cond` unit skip mask). | — |
| `k.store_indexed_pair(bank, hreg, offset, val)` | Paired indexed store hint (gated off by default: `ExportConfig::pair_indexed_stores = false`). | Bare dual-`stb2_8c` bundles alias to 1 word on DSP5 silicon. |
| `k.load_reg_indirect(bank, addr)` | Register-indirect load (`ldreg_bN`). | — |
| `k.store_reg_indirect(bank, addr, val)` | Register-indirect store (`streg_bN`). | Emitter handles `R`/`Y` swap + `+ 8` (Law 35). |
| `k.read_f5(y)` | Read `hreg` / F5 source (`f5 rD, -rY`, e.g. `y = 9` reads `h5`). | Shares shifter/H-pipe mutex with `cmp` and `hset`. |
| `k.add_h_mod512(val, hreg)` | Add hidden index register `h4..h7` via `f6 rD, -r4..-r7` (`0x8f6c..0x8f6f`). | Silicon-verified on DSP2 for all four selectors (`h4..h7`); `f6(Y>=8)` shares H-pipe mutex with `hset`. |

### Division, Splits & Special Function Units (`Sig`, `KernelBuilder`)
`recip_seed`, `sqrt_split`, `log2_split`, and `dsp6_env_*` require **DSP6 (`DSPM`)** and will fail `System::link()` if placed on `DSP0..5`. Note that `exp_split` (`expsplit`) is **also live-verified on DSP0** (`k1_dsp0`).

| Function | Description | Constraints / Nuances |
|---|---|---|
| `sig.frexp()` | Split `sig` into `(mantissa, exponent)` (`frexp`). | 2 outputs (`rD`, `rD+1`). |
| `sig.div_seed(den)` | Initial reciprocal seed step for division (`divseed`), returning `(d, d1, y)`. | 3 outputs; pair with 3× `Sig::newton` for full precision. |
| `Sig::newton(d, d1, y)` | One Newton-Raphson refinement step (`newton`), returning `(d*d1, 2 - d1*y, d1*y)`. | 3 outputs; consumes both multipliers (`mul_units = 2`). |
| `sig.div(den)` | Full 4-instruction hardware division (`div_seed` + 3× `Sig::newton`). | Costs 4 cycles sequentially; avoid inside tight inner loops if `recip_seed` (DSP6) or pre-inverted params work. |
| `sig.recip_seed()` | Hardware reciprocal seed (`recipseed`), returning 3 split values. | **DSP6 only**; both `rD` and `rD+1` ready at `delta = 1`, 1/cycle pipelined. |
| `sig.sqrt_split()` | Hardware square-root split (`sqrtsplit`), returning 3 split values. | **DSP6 only**; ready at `delta = 1`, 1/cycle pipelined. |
| `sig.exp_split()` | Hardware base-2 exponential split (`expsplit`), returning 2 split values. | **DSP6 & DSP0** (`k1_dsp0`); ready at `delta = 1`, single-issue (`<= 1`/cycle on DSP0). |
| `sig.log2_split()` | Hardware base-2 logarithm split (`log2split`), returning 2 split values. | **DSP6 only**; ready at `delta = 1`, 1/cycle pipelined. |
| `k.dsp6_env_write(ch, reg, v)` | Write `v` to DSP6 envelope hardware channel `ch` register `reg`. | **DSP6 only**; side-effecting peripheral write. |
| `k.dsp6_env_write_if(cond, ch, reg, v)` | Conditionally write `v` to DSP6 envelope channel `ch` register `reg`. | **DSP6 only**; predicated via `cond` unit. |

### Stereo Pairs, Layout Tables & Views (`src/stereo.rs`)

Prefer named layout tables over `k.slot(base + i)` arithmetic (see `mc-1r1/dsp/k42_layout.rs`, `k1_dsp0.rs`, `k2_dsp2.rs`):

| Type | Purpose |
|---|---|
| `StereoSig(pub [Sig; 2])` | Pair of `Sig` values with elementwise arithmetic (`+`, `-`, `*`, unary `-`), `new`, `splat`, `l`/`r`, `swap`, `round`, `abs`, `clamp`, `clamp_unit`, `min`/`max`, `shl`/`shr`, `wrap`/`tri`/`mod2`, `floor`/`ceil`/`sign`, `div`, `lerp`, `rot2x2(diag, cross)`, `select`, and `map`. |
| `Cells` / `CellsView` | Named contiguous mono cell range (`Cells::at(base, len)`). |
| `StereoCells` / `StereoView` | Named stereo cell range: `at(base, len)` (block L then R), `interleaved(base, len)` (L,R,L,R), `pair(base)` (adjacent pair), or `split(l_base, r_base, len, l_stride, r_stride)` (cross-bank L/R runs). |
| `ParamsCells` / `ParamsView` | Read-only named parameter bank range (`ParamsCells::at(base, len)`). |
| `FoldCells` | Modulo-folded coefficient table (`base + i % len`, accessed via `k.slot_folded`). |
| `IndexedView` / `StereoIndexedView` | `h4..h7`-indexed mono or stereo views (`get`/`set` emit `ldidx`/`stidx` or 10-bit `ldf`/`stf`). |
| `RelocCellsView` | Relocatable `MemRef`-backed cell view for `System::link()` modules. |

### Reusable DSP Combinators (`src/combinators.rs`)

| Helper | Description |
|---|---|
| `dot2` / `dot2_stereo` | 2-tap multiply-accumulate (`a*c0 + b*c1`). |
| `sum` / `sum_stereo` | Sum slice of `Sig` / `StereoSig`. |
| `one_pole` / `one_pole_stereo` / `OnePole` / `StereoOnePole` | One-pole smoother / lowpass. |
| `DelayLine` / `StereoDelayLine` / `IndexedDelayLine` / `StereoIndexedDelayLine` | Fixed or `hreg`-indexed delay-line state helpers. |
| `schroeder_allpass` / `schroeder_allpass_stereo` / `Allpass` / `StereoAllpass` | Schroeder allpass stage helpers. |
| `StereoBiquadCoeffs` / `StereoBiquad` | Paired stereo Direct-Form-I biquad wrapper. |

### Delay Taps, Biquad Helpers & Opaque Escape Hatches

| Function | Description | Constraints / Nuances |
|---|---|---|
| `k.delay_tap1(hreg, addr)` | Request 1-word IDM/EDM delay-memory tap via `hreg` at `addr` and return it. | Uses Bank-2 `ldb2_8a` load; `hreg` (`H4..H7`) is set before `tapreq`. |
| `k.delay_tap3(hreg, addr)` | Request 3-word interpolated delay-memory tap `(s0, s1, frac)` via `hreg` at `addr`. | Uses 3 Bank-2 `ldb2_8a` loads (`4000..4002`). |
| `BiquadState::at(k, addrs)` | Bind a Direct-Form-I biquad state `[x1, x2, y1, y2]` to 4 fixed addresses. | — |
| `BiquadState::alloc(k, prefix)` | Allocate 4 symbolic Bank-0 state slots for a Direct-Form-I biquad. | Resolved by `System::link()`. |
| `biquad.step_df1(x, &coeffs)` | Compute 1 Direct-Form-I biquad step `b0*x + b1*x1 + b2*x2 + a1*y1 + a2*y2` and update state. | Leaves output unfused (call `.round()` if quantizing before next stage). |
| `k.opaque(tag, raw_words, inputs, n_out)` | Emit unbridged raw instruction words returning `n_out` `Sig` outputs. | Escape hatch only; disables fusion/scheduling freedom. |
| `k.opaque_void_if(cond, tag, raw_words, inputs)` | Conditionally emit a side-effecting raw instruction with `0` outputs. | `n_out` is fixed at 0 so SSA values cannot be uninitialized. |

### Comparisons, Predication & Control Flow (`Cond`, `select`, `branch`)

| Function | Description | Constraints / Nuances |
|---|---|---|
| `sig.cmp_in(y, group, cc)` | Compare `sig` against `y` (`cmp` + `setflags`), returning a `Cond` on `group`/`cc`. | Mutates hardware condition flags (`FlagGroup::G0..G3`). |
| `sig.gt(y)` | Compare `sig > y` on `FlagGroup::G1`, returning `Cond`. | Same flag-group mutation rules as `cmp_in`. |
| `sig.ge(y)` | Compare `sig >= y` on `FlagGroup::G1`, returning `Cond`. | Same flag-group mutation rules as `cmp_in`. |
| `sig.lt(y)` | Compare `sig < y` on `FlagGroup::G1`, returning `Cond`. | Same flag-group mutation rules as `cmp_in`. |
| `sig.le(y)` | Compare `sig <= y` on `FlagGroup::G1`, returning `Cond`. | Same flag-group mutation rules as `cmp_in`. |
| `sig.eq(y)` | Compare `sig == y` on `FlagGroup::G1`, returning `Cond`. | Same flag-group mutation rules as `cmp_in`. |
| `cond.not()` | Invert a `Cond` predicate without re-running `cmp`. | Free (encoded in `cond` unit polarity). |
| `select(cond, on_true, on_false)` | Branchless conditional selection returning `on_true` or `on_false`. | Evaluates both inputs; prefer over `branch_val` when arms have no side effects. |
| `k.branch(cond, on_true, on_false)` | Emit a multi-block void CFG branch (`jmp` + merge block). | Closures must be `'static` (use `move` with `Copy` handles: `Sig`, `Slot`, `Ring`, `Poked`). |
| `k.branch_val(cond, on_true, on_false)` | Emit a value-returning multi-block CFG branch merged via an SSA block parameter. | Closures must be `'static`; use when arms have side effects (`set`, `push`, etc.). |

---

## 4. How Rust Translates to Scheduled Microcode

1. **Lazy expression fusion & eager `eval`:** Writing `a * c0 + b * c1 + acc` builds an expression DAG. Without `.round()`, `edsl.rs` fuses sum-of-products into single `mac_p1` / `mac_p1w*` / `mac_p1p2*` / `mad` / `ymacd` instructions (in full Q63.64 internal precision). Calling `.round()` inserts an `Expr::Barrier`, forcing a rounded register result at that point. In register-accumulating loops, call `k.eval(acc)` / `k.eval_stereo(acc)` per iteration so lazy `Sig` trees don't stay live until the post-loop store.
2. **Register pressure, spilling & `shadow_spill` (`src/sched_export.rs`):** The BMC DSP has 8 general registers (`r0..r7`). When live values exceed 8, Belady rematerialization/spilling runs before scheduling; `shadow_spill` (default ON, `DSP_SHADOW_SPILL=0` to disable) uses Unit-B `f6` SAVE/POP within the exact depth-3 per-register shift-register law (`MAX_F6_DEPTH = 3`). Pressure-gated `fuse_ymacd` (default ON, `DSP_FUSE_YMACD=0` to disable) folds eligible `Mul+Add` pairs into `ymacd`.
3. **VLIW packing (`sched/cpsat_sched.py` → `sched/emit_asm.py`, `SCHED_MODEL_VERSION = 8`):** CP-SAT packs independent ops into multi-unit bundles (`M, A, B, T, C`) subject to live-verified hardware constraints:
   - Shared **2-multiplier budget** across `M` and `A` (`sum(mul_units) <= 2` per cycle: 2-product MACs cannot co-issue with `mul`/`mad`/`ymacd`).
   - Per-bank transfer port limits: `<= 2R / <= 2W` per cycle on Banks `0/1/3/6`, **`<= 1R / <= 1W`** per cycle on Bank `4` (`MXM`), and **`<= 1R / <= 1W`** per cycle on Bank `5` (`DPC`).
   - Single-issue & mutex rules: `<= 1`/cycle for `min`/`max`/`absy`/`absx`/`absxy`/`expsplit`; `cmp | f5`, `cmp | max`, `hset | setflags`, and `f5`/`f6(Y>=8) | hset` are mutually exclusive in a cycle.
   - `call` / `call_if_else` delay-slot guard (Law 31): `link_program.py` steers `PC+1` writes off callee-clobbered registers.
   - Cross-block `k.branch_val` SSA parameters are materialized via `param_binds` and exact CP-SAT fallback for small successor blocks.
   - Slot-array byte-start limits and `asm.py` assembly using `quarantine = "off"` (`exact`/`measured` variants only).

---

## 5. What Must Be Avoided

- **No Rust `if`/`for`/`while` on `Sig` values:** Rust control flow runs on the host while *building* the kernel, not on the DSP. Use `select`, `set_if`, `k.branch`, or `k.branch_val` for runtime conditions. (Static Rust `for` loops over fixed arrays/channels *are* fine and unroll cleanly.)
- **Don't omit `.round()` on stage boundaries:** Fusing across a rounding point changes intermediate precision; keep `.round()` wherever the algorithm (or stock kernel) quantizes before clamping, multiplying, or storing.
- **Don't hoard >8 live `Sig`s unnecessarily:** Keeping many intermediate values live across unrelated stages forces spills/remats and hurts bundle density.
- **Don't accumulate lazy `Sig` trees across loop iterations:** Call `k.eval` / `k.eval_stereo` on loop-carried accumulators so intermediates don't inflate `peak_live` and cause spills.
- **Don't use DSP6-only ops on DSP0–5:** `recip_seed`, `sqrt_split`, `log2_split`, and `dsp6_env_write` only exist on DSP6 (`expsplit` is also supported on DSP0).
- **Avoid `k.opaque(...)` for normal code:** Only use it as a temporary escape hatch for unbridged hardware ops; it blocks optimization and scheduling freedom.

---

## 6. Worked Optimization Example: Stereo Direct-Form-I Biquad

A stereo Direct-Form-I biquad computes $y = b_0 x + b_1 x_1 + b_2 x_2 + a_1 y_1 + a_2 y_2$ per channel. Below is the **exact** measured difference between a naive eDSL implementation and an optimized one targeting DSP4.

### Naive Implementation (52 ops, 11 cycles, 97 halfwords, peak live 5)

```rust
let (in_l, in_r) = (k.slot(0x2030), k.slot(0x2031));
let (out_l, out_r) = (k.slot(0x2032), k.slot(0x2033));
let (b0, b1, b2, a1, a2) = (k.slot(0xc000), k.slot(0xc001), k.slot(0xc002), k.slot(0xc003), k.slot(0xc004));
let (lx1, lx2, ly1, ly2) = (k.slot(0x0080), k.slot(0x0081), k.slot(0x0082), k.slot(0x0083));
let (rx1, rx2, ry1, ry2) = (k.slot(0x0084), k.slot(0x0085), k.slot(0x0086), k.slot(0x0087));

let xl = in_l.get();
let l_p0 = (xl * b0.get()).round();
let l_p1 = (lx1.get() * b1.get()).round();
let l_p2 = (lx2.get() * b2.get()).round();
let l_p3 = (ly1.get() * a1.get()).round();
let l_p4 = (ly2.get() * a2.get()).round();
let yl = ((((l_p0 + l_p1).round() + l_p2).round() + l_p3).round() + l_p4).round();
lx2.set(lx1.get()); lx1.set(xl); ly2.set(ly1.get()); ly1.set(yl); out_l.set(yl);
// ...same pattern repeated for right channel...
```

**Why it packs poorly (actual emitted schedule):**
```text
 0: ld r1, [2031]@0 | ld r7, [c000]@1 | ld r6, [0084]@2 | ld r0, [c001]@3 | ld r5, [0084]@4
 1: mul r4, r1, r7 | mul r6, r6, r0 | ld r7, [c000]@0 | ld r2, [0080]@1 | ld r3, [0085]@2 | ld r0, [c002]@3 | st r1, [0084]@4
 2: addxy r5, r4, r6 | mul r1, r3, r0 | ld r0, [2030]@0 | ld r6, [c001]@1 | ld r4, [0081]@2 | ld r3, [0080]@3 | st r5, [0085]@4
 3: mul r6, r0, r7 | mul r3, r2, r6 | ld r7, [c002]@0 | st r3, [0081]@1 | st r0, [0080]@2 | ld r0, [0086]@3 | ld r2, [c003]@4
 ... (8 more cycles of separate `mul`, `addxy`, and `ld [c00x]`/`ld [008x]`) ...
10: st r4, [0082]@0 | st r4, [2032]@1 | st r6, [0086]@2 | st r6, [2033]@3
```
1. **Over-rounding blocks MAC fusion:** Calling `.round()` after every `*` and `+` forces **10 `mul` + 8 `addxy`** instructions instead of 2-product MACs.
2. **Coefficients in `ENV` slots (`c000..c004`):** Forces **10 `ld [c00x]`** loads across both channels (throttled by Bank 6's `<= 2` reads/cycle cap).
3. **Duplicate `.get()` calls:** Re-calling `lx1.get()` / `ly1.get()` for the delay-line shift emits redundant Bank-0 loads (`ld r6, [0084] | ld r5, [0084]` in cycle 0).

---

### Optimized Implementation (26 ops, 8 cycles, 78 halfwords, peak live 6)

```rust
let (in_l, in_r) = (k.slot(0x2030), k.slot(0x2031));
let (out_l, out_r) = (k.slot(0x2032), k.slot(0x2033));
let c = BiquadCoeffs {
    b: [k.poked32("b0", 1.0), k.poked32("b1", 0.0), k.poked32("b2", 0.0)],
    a: [k.poked32("a1", 0.0), k.poked32("a2", 0.0)],
};
let st_l = BiquadState::at(k, [0x0080, 0x0081, 0x0082, 0x0083]);
let st_r = BiquadState::at(k, [0x0084, 0x0085, 0x0086, 0x0087]);

let yl = st_l.step_df1(in_l.get(), &c).round();
let yr = st_r.step_df1(in_r.get(), &c).round();
out_l.set(yl);
out_r.set(yr);
```

**Emitted VLIW schedule (8 cycles total, −50% IR ops, −27% cycles, −20% code size):**
```text
 0: ld r6, [2030]@0 | ld r5, [0080]@1 | ld r4, [2031]@2 | ld r3, [0084]@3
 1: mac_p1wc3 r0, r4, #raw.30000000@10:32, #raw.00000000@6:32, r3 | ld r1, [0085]@1 | ld r2, [0086]@2
 2: mac_p1p2c3 r0, r1, #raw.00000000@10:32, #raw.00000000@6:32, r2, r0 | st r6, [0080]@1 | st r3, [0085]@2
 3: ld r3, [0081]@0 | st r4, [0084]@1
 4: mac_p1wc3 r1, r6, #raw.30000000@10:32, #raw.00000000@6:32, r5 | ld r4, [0082]@1 | st r5, [0081]@2
 5: mac_p1p2c3 r7, r3, #raw.00000000@10:32, #raw.00000000@6:32, r4, r1 | ld r3, [0083]@1 | ld r1, [0087]@2
 6: mad r7, r3, #raw.00000000@4:32 | mad r0, r1, #raw.00000000@8:32 | st r4, [0083]@0 | st r2, [0087]@1
 7: st r7, [0082]@0 | st r0, [0086]@1 | st r7, [2032]@2 | st r0, [2033]@3
```
1. **Expression fusion:** Leaving out intermediate `.round()` lets each 5-tap biquad collapse into **3 instructions**: `mac_p1wc3` (`b0*x + b1*x1`) → `mac_p1p2c3` (`acc + b2*x2 + a1*y1`) → `mad` (`acc + a2*y2`), with a single `.round()` at the output.
2. **Poked immediates (`k.poked32`):** Zero coefficient `ld`s and zero registers spent on coefficients, while remaining ARM-patchable in PRG RAM.
3. **Dense multi-unit interleaving:** `BiquadState::step_df1` reads each state cell once (`<= 2` Bank-0 reads/cycle), overlaps state shifts (`st`) with MACs, packs both channels' final `mad`s (`1 + 1 = 2` multipliers) in cycle 6, and retires all 4 final stores (`2` Bank-0 + `2` Bank-1) in cycle 7.

---

## Multi-Section Programs, Outlined Subroutines & High-Level Control Flow

The BMC DSP hardware provides a full `C`-slot subroutine and control-flow sub-ISA (live-verified on DSP5):
- `call 0xNNNN` (`0x00aY`): pushes return PC (bundle after 1-bundle delay slot) and jumps to absolute PRG halfword `0xNNNN`.
- `ret` (`0x00f8`): pops return PC with a 1-bundle delay slot; can be predicated by a sibling `cond` unit.
- `jmp_abs 0xNNNN` (`0x008Y`): absolute jump without pushing a return link (1-bundle delay slot), used for tail calls.
- Predicated dual-call (`3b06 00a0 00a2 <cond> <on_false> <on_true>`): single-cycle two-way dispatch selecting between two subroutines.

Rather than authoring raw addresses or manual `0x001F` barriers, use the plain-method `Program` builder (`bmc_edsl::program::Program`, re-exported in `bmc_edsl::prelude`).

### Default Mode (Original Segments — Compiler & Linker Own Layout)

```rust
use bmc_edsl::prelude::*;

let mut prog = Program::new("my_effect");

// Pattern 1 (preferred for math/curve helpers): direct register-passed subroutines.
// Default ABI: inputs in `r0..r(k-1)`, return in `r0`. The linker schedules callees
// leaves-first, computes each callee's exact clobbered-register mask, and keeps caller
// values live across calls in untouched registers with ZERO Bank-1 spill traffic!
let soft_clip = prog.define_reg_sub1("soft_clip", |_k, x| (x * 0.5).clamp(-0.5, 0.5));
let mix2      = prog.define_reg_sub2("mix2",      |_k, a, b| a * 0.75 + b * 0.25);

// Pattern 3 (Bank-1 staging call frames): `define_sub1` / `define_sub2` are also
// available when a subroutine is large enough to clobber all 8 registers.

// Void subroutines support early returns (`return_if`) and tail calls (`tail_call`).
let tail_fn = prog.define_sub("tail_fn", |k| { k.slot(0x2005).set(0.75); });
let guarded = prog.define_sub("guarded", |k| {
    let x = k.slot(0x2010).get();
    k.return_if(x.lt(0.0));          // `ret | cond 5, 1, 0`
    k.slot(0x2000).set(x);
    k.tail_call(&tail_fn);           // `jmp_abs <resolved>`
});

prog.set_main(|k| {
    let in0 = k.slot(0x2010).get();
    let in1 = k.slot(0x2011).get();
    let sum = in0 + in1;             // stays live across reg-ABI calls in an untouched register!
    let a = k.call_reg1(&soft_clip, in0);
    let b = k.call_reg1(&soft_clip, in1);
    let m = k.call_reg2(&mix2, a, b);
    k.call(&guarded);
    k.call_if_else(in0.gt(0.0), &tail_fn, &guarded); // fused single-bundle `3b06` dual-call
    k.switch_call(in1, &[(0.0, &tail_fn), (0.25, &guarded)], Some(&tail_fn));
    k.slot(0x2002).set(m);
    k.slot(0x2003).set(sum);
});

prog.validate()?;
```

Compile and link the exported `Program` JSON with `sched/link_program.py`:
- Schedules subroutines leaves-first to compute exact `clobbered_regs` masks, injects callee clobber intervals into callers, places `main` in section 0 with the silicon-required `f7 r7, r0` (`0x0a02 0xff70`) halt before `[0x001F, 0x0001]`, packs `SubPlacement::Auto` subroutines tightly after the barrier, and patches every symbolic `call` / `jmp_abs` slot word to its exact 0-based `PRG` halfword address.
- Simulate the full multi-section program in Rust before touching silicon via `Interpreter::step_program(&prog, &mut state)`.

### Explicit Opt-In Mode (Strict Stock Matching & Resident Hooks)

When matching a stock Roland segment or calling resident firmware entry points, opt in explicitly:
- `prog.define_reg_sub_with_abi("poly", RegAbi::custom(&[3], &[0], &[4]), SubPlacement::Auto, |k, args| ...)` — pins exact input/output/preserved registers (e.g. stock `seg 3` `r3 -> r0` preserving `r4`), composable with fused two-way `k.call_reg_if_else(cond, &poly_pos, &poly_neg, &[x])`.
- `prog.declare_extern_sub("res_5800", 0x5800)` / `prog.declare_extern_reg_sub("ext_poly", 0x4481, abi, &[0, 5, 6])` — binds a fixed 16-bit absolute `PRG` halfword address (`CallTarget::Abs`).
- `prog.define_sub_at("sec1_ring", SubPlacement::AtHw { prg_hw: 0x3d33 }, |k| { ... })` — pads with `0x0001` NOPs to land at an exact halfword address (or errors if already past it).
- `prog.define_sub_at("sec1_ring", SubPlacement::Section { index: 1 }, |k| { ... })` — pins the subroutine to an explicit `0x001F`-delimited section.
- `Cond::from_cc(CondCode(4))` — references a raw 5-bit hardware condition code directly (e.g. `k.call_if_else(Cond::from_cc(CondCode(4)), &res_5800, &sec1_ring)` emits verbatim `3b06 00a0 00a2 0812 3d33 5800`).


