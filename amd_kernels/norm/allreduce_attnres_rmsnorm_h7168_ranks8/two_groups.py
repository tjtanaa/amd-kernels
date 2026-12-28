# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Eight-rank bf16 all-reduce + AttnRes mix + RMSNorm, straight-line, two workgroups a row.

Exchange protocol, arithmetic and result bits are those of amd-kernels norm/allreduce_attnres_rmsnorm_h7168_ranks8 (credit
there; its docstring explains the mailboxes). What differs is only what the waves wait for:

- Loads and stores share one in-order wait counter: a load issued behind a system-scope store waits for that store's
  acknowledgement (a link round trip). So every load leaves before the first send, and no send sits in a branch (there
  the compiler waits for everything): a thread also stores the slice of its own rank, which nobody reads. The number of
  bank rows is a compile-time constant for the same reason.
- Waves 0-3 and 4-7 of a row run on two compute units of one chiplet: half the arithmetic and half the load path a unit.
  The wave sums stay the same, in the same order; each group hands its waves' sums to the other through ``arg_pair``
  (agent scope, EMPTY = not there, the reader puts EMPTY back before the launch ends).
- The own reduced slice goes through the own mailbox, phase 2 is asked for before the bank mix, wave sums run in lockstep.
- The call counter is raised by the second group after it has heard from the first one, which has then read it.

Two units of a chiplet must come free for the launch to run through: rows start in order on every chiplet, so the lowest
unfinished row always gets its place.
"""
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import const_expr, range_constexpr
from flydsl.expr.typing import as_ir_value
from flydsl.expr.typing import Vector as Vec

from .kernel import (
    BANK_ROWS, BUF_BYTES, EMPTY, LOG2E, MAX_ROWS, NC, NW, PACKS, PART_N, PART_POST, PART_PRE, ROW_B, SLICE_B, SLICE_T,
    _any_empty, _dot, _hsum, _sendable, _unpack, _wave_sum,
)
from .norm_math import (
    H, PRELOAD_HINTS, SYS, WORLD, _dpp_f, _global_ptr, compiler_barrier, exp2, lds_arrive, lds_wait, load_ptrs, pk_bf16,
    rsq, sel8,
)

SC1 = 0x10  # agent scope
REAL = WORLD  # < 8 (one-card slices: 0): the mailboxes of ranks REAL.. are this card's own, this rank fills their slots
PAIR_BYTES = MAX_ROWS * 2 * 4 * 5 * 16  # [row][writing group][wave][packet]


def grid_groups(rows: int) -> int:
    """Groups b and b + 8 are one row: groups go round the eight chiplets."""
    return (rows + 7) // 8 * 16


def wave_sums_lane63(accs):
    """wave_sum_lane63 of several values in lockstep: the same additions in the same order, no wait states between."""
    accs = list(accs)
    for sh in (8, 4, 2, 1):
        ds = [_dpp_f(a, 0x110 + sh) for a in accs]
        accs = [a + d for a, d in zip(accs, ds)]
    ds = [_dpp_f(a, 0x142, row_mask=0xA, old=a) for a in accs]
    accs = [d + a for a, d in zip(accs, ds)]
    ds = [_dpp_f(a, 0x143) for a in accs]
    return [a + d for a, d in zip(accs, ds)]


@functools.cache
@launcher
def compile_two_groups(has_prefix: bool, out_norm: bool, nb: int):
    """``nb``: bank rows that take part (0..8)."""
    real = REAL
    block = 64 * 4
    name = ("allreduce_attnres_rmsnorm_h7168_ranks8" + ("_prefix" if has_prefix else "") + ("_norm" if out_norm else "")
            + f"_nb{nb}_two_groups")
    NQ = (nb + 3) // 4  # packets of four bank sums a kind

    @fx.struct
    class Shared:
        part: fx.Array[fx.Float32, PART_N, 16]
        cnt: fx.Array[fx.Int32, 4]

    @flyc.kernel(name=name, known_block_size=[block, 1, 1])
    def kernel(
        i32_me: fx.Int32, arg_x: fx.Int64, arg_bufs: fx.Int64, arg_cnt: fx.Int64, arg_pre: fx.Int64, i32_spre: fx.Int32,
        arg_pout: fx.Int64, i32_spout: fx.Int32, arg_bank: fx.Int64, i32_sbm: fx.Int32, i32_sbr: fx.Int32,
        i32_m: fx.Int32, i32_widx: fx.Int32, arg_nw: fx.Int64, arg_qk: fx.Int64, arg_ow: fx.Int64, arg_out: fx.Int64,
        i32_eps: fx.Int32, i32_oeps: fx.Int32, arg_pair: fx.Int64,
    ):
        tl, b = fx.thread_idx.x, fx.block_idx.x
        row, gi = (b // 16) * 8 + b % 8, (b // 8) % 2
        tx = gi * block + tl  # thread of the row, 0 .. 511
        smem = fx.SharedAllocator().allocate(Shared).peek()
        l_cnt = fx.Int32(fx.ptrtoint(smem.cnt.ptr))
        l_part = fx.Int32(fx.ptrtoint(smem.part.ptr))
        inv_h = fx.Float32(1.0 / H)
        eps = i32_eps.bitcast(fx.Float32)
        lane, wl = tl % 64, tl // 64
        zero4 = Vec.filled(4, 0.0, fx.Float32)
        empty = Vec.from_elements([fx.Int32(EMPTY)] * 4, fx.Int32)
        nwo = 4 - gi  # compute waves of this group: 4 and 3
        nwp = NW - nwo

        def at(addr, nbytes):
            return buffer_ops.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)

        def pack(rsrc, o, mask=None, cm=0):
            return Vec(buffer_ops.buffer_load(rsrc, o, vec_width=4, dtype=fx.Int32, mask=mask, cache_modifier=cm))

        def poll_all(rs, addrs, oks, firsts, cm):
            """The packets at byte offsets ``addrs`` (where ``oks``), read again together until none holds an EMPTY word."""
            n = len(addrs)
            big = Vec.from_elements([fx.Int32(f[k]) for f in firsts for k in range(4)], fx.Int32)
            while _any_empty(big, n):
                compiler_barrier()
                news = [pack(rs, a // 4, ok, cm) for a, ok in zip(addrs, oks)]
                big = Vec.from_elements([fx.Int32(v[k]) for v in news for k in range(4)], fx.Int32)
            return [Vec.from_elements([fx.Int32(big[4 * i + k]) for k in range(4)], fx.Int32) for i in range(n)]

        def share(vals, first, packet, c):
            """Lane 63's ``vals`` of every compute wave of the row into this group's LDS (values ``first``...): own waves
            directly, the other group's through memory. Returns when all are there. A None packet is not used."""
            part = smem.part.ptr
            nq = len(vals) // 4
            use = [q for q in range(nq) if vals[4 * q] is not None]
            slots = [4 * q + n_ for q in use for n_ in range(4)]
            live = [vals[i_] for i_ in slots]
            pr = at(arg_pair, PAIR_BYTES)
            for q in range_constexpr(nq):
                if const_expr(q in use):
                    pk4 = _sendable(Vec.from_elements([fx.Float32(vals[4 * q + n_]) for n_ in range(4)], fx.Float32).bitcast(fx.Int32))
                    buffer_ops.buffer_store(pk4, pr, (((row * 2 + gi) * 4 + wl) * 5 + packet + q) * 4, mask=lane == 63, cache_modifier=SC1)
            if lane == 63:
                for i_ in range_constexpr(len(live)):
                    part[(first + slots[i_]) * 8 + 4 * gi + wl] = live[i_]
            if lane == 0:
                lds_arrive(l_cnt + 4 * c)
            if wl == 0:
                nu = len(use)
                w_ = lane // nu
                qi = lane - w_ * nu
                q_ = fx.Int32(use[0])
                for i_ in range_constexpr(1, nu):
                    q_ = (qi == i_).select(fx.Int32(use[i_]), q_)
                okp = w_ < nwp
                ap = (((row * 2 + 1 - gi) * 4 + w_) * 5 + packet + q_) * 16
                got, = poll_all(pr, [ap], [okp], [pack(pr, ap // 4, okp, SC1)], SC1)
                if okp:
                    for n_ in range_constexpr(4):
                        part[(first + q_ * 4 + n_) * 8 + 4 * (1 - gi) + w_] = fx.Int32(got[n_]).bitcast(fx.Float32)
                if lane == 0:
                    lds_arrive(l_cnt + 4 * c)
                buffer_ops.buffer_store(empty, pr, ap // 4, mask=okp, cache_modifier=SC1)
            lds_wait(l_cnt + 4 * c, nwo + 1)

        def exchange(xrow, bs, mine, rs_mine, slot32):
            """The eighth wave: phase 1 in, reduce, phase 2 out (own slice too)."""
            cl = tx - NC
            fx.rocdl.s_setprio(3)
            own_idx = [cl, cl + 64]
            own_ok = [cl >= 0, cl < SLICE_T - 64]
            own_part = [pack(xrow, (i32_me * SLICE_T + own_idx[j]) * 4, own_ok[j]) for j in range_constexpr(2)]
            flat = [(s, j) for j in range(2) for s in range(WORLD)]
            la = [slot32(0, s) + own_idx[j] * 16 for s, j in flat]
            lok = [(i32_me != s) & own_ok[j] for s, j in flat]
            polled = poll_all(rs_mine, la, lok, [pack(rs_mine, a // 4, ok, SYS) for a, ok in zip(la, lok)], SYS)
            sends = []
            for j in range_constexpr(2):
                srcs = [(i32_me == r_).select(own_part[j], polled[j * WORLD + r_]) for r_ in range(WORLD)]
                lo = (srcs[0] << 16).bitcast(fx.Float32)
                hi = (srcs[0] & -65536).bitcast(fx.Float32)
                for r_ in range_constexpr(1, WORLD):
                    lo = lo + (srcs[r_] << 16).bitcast(fx.Float32)
                    hi = hi + (srcs[r_] & -65536).bitcast(fx.Float32)
                sends.append(_sendable(Vec.from_elements([pk_bf16(lo[i], hi[i]) for i in range_constexpr(4)], fx.Int32)))
            for d in range_constexpr(WORLD):
                rs_d = at(bs[d], BUF_BYTES)
                for j in range_constexpr(2):
                    src = fx.Int32(d) if d >= real else i32_me
                    buffer_ops.buffer_store(sends[j], rs_d, (slot32(1, src) + own_idx[j] * 16) // 4, mask=own_ok[j], cache_modifier=SYS)
            for i in range_constexpr(len(la)):
                buffer_ops.buffer_store(empty, rs_mine, la[i] // 4, mask=lok[i], cache_modifier=SYS)

        def compute(xp, bs, cr, e, rs_mine, slot32):
            """The seven compute waves: bank loads out, send phase 1, bank sums and mix, receive phase 2, prefix, norm."""
            off = [(tx + p * NC) * 4 for p in range(PACKS)]  # dword offsets of this thread's 16 B packs
            sl = tx // SLICE_T  # slice of pack 0 (pack 1 lies in slice sl + 4)
            idx = tx - sl * SLICE_T
            bank = at(arg_bank + fx.Int64(row) * fx.Int64(i32_sbm) * 2, (BANK_ROWS * i32_sbr + H) * 2)
            wnw, wqk = at(arg_nw, ROW_B), at(arg_qk, ROW_B)
            wr_ = [(pack(wnw, off[p]), pack(wqk, off[p])) for p in range_constexpr(PACKS)]
            vb = [[pack(bank, r * (i32_sbr // 2) + off[p]) for p in range_constexpr(PACKS)] for r in range_constexpr(nb)]
            if const_expr(has_prefix):
                prr = at(arg_pre + fx.Int64(row) * fx.Int64(i32_spre) * 2, ROW_B)
                pv = [pack(prr, off[p]) for p in range_constexpr(PACKS)]
            if const_expr(out_norm):
                wow = at(arg_ow, ROW_B)
                wo_ = [pack(wow, off[p]) for p in range_constexpr(PACKS)]
            fx.rocdl.sched_barrier(0)
            for p in range_constexpr(PACKS):
                k = sl + 4 * p
                sv, ad = _sendable(xp[p]), sel8(k, bs) + fx.Int64(slot32(0, (k >= real).select(k, i32_me) if real < WORLD else i32_me)) + fx.Int64(idx) * 16
                _llvm.StoreOp(as_ir_value(sv), _global_ptr(ad), nontemporal=True, alignment=16)
            fx.rocdl.sched_barrier(0)
            w1 = []
            for p in range_constexpr(PACKS):
                a, b_ = _unpack(wr_[p][0]), _unpack(wr_[p][1])
                w1.append((a[0] * b_[0], a[1] * b_[1]))
            raw = []
            for r in range_constexpr(nb):
                s4, d4 = zero4, zero4
                for p in range_constexpr(PACKS):
                    v = _unpack(vb[r][p])
                    s4 = _dot(v, v, s4)
                    d4 = _dot(v, w1[p], d4)
                raw += [_hsum(s4), _hsum(d4)]
            if const_expr(nb > 0):
                got = wave_sums_lane63(raw)
                sums = [(got[2 * (q % 8) + q // 8] if q % 8 < nb else fx.Float32(0.0)) if q % 8 // 4 < NQ else None for q in range(2 * BANK_ROWS)]
            else:
                sums = [fx.Float32(0.0)] * 4 + [None] * 12  # the counter's hand-over still needs a packet
            share(sums, PART_PRE, 0, 0)
            buffer_ops.buffer_store(e + 1, cr, row, mask=tx == block)  # every group of the row has read it
            lb = [_wave_sum(l_part, PART_PRE + BANK_ROWS + r) * rsq(_wave_sum(l_part, PART_PRE + r) * inv_h + eps)
                  for r in range_constexpr(nb)] or [fx.Float32(-3.0e38)]
            mb = lb[0]
            for r in range_constexpr(1, nb):
                mb = (lb[r] > mb).select(lb[r], mb)
            eb = [exp2((lb[r] - mb) * LOG2E) for r in range_constexpr(nb)] or [fx.Float32(0.0)]
            den_b = eb[0]
            for r in range_constexpr(1, nb):
                den_b = den_b + eb[r]
            addrs = [slot32(1, sl + 4 * p) + idx * 16 for p in range(PACKS)]
            yes = [tx >= 0] * PACKS
            compiler_barrier()
            first2 = [pack(rs_mine, addrs[p] // 4, yes[p], SYS) for p in range(PACKS)]
            fx.rocdl.sched_barrier(0)
            m0e, m0o, m1e, m1o = zero4, zero4, zero4, zero4
            for r in range_constexpr(nb):
                a0, a1 = _unpack(vb[r][0]), _unpack(vb[r][1])
                m0e, m0o = m0e + a0[0] * eb[r], m0o + a0[1] * eb[r]
                m1e, m1o = m1e + a1[0] * eb[r], m1o + a1[1] * eb[r]
            mix_b = [(m0e, m0o), (m1e, m1o)]
            sbb = zero4
            for p in range_constexpr(PACKS):
                sbb = _dot(mix_b[p], mix_b[p], sbb)
            sbb, = wave_sums_lane63([_hsum(sbb)])
            dpk = poll_all(rs_mine, addrs, yes, first2, SYS)
            u, upk = [], []
            for p in range_constexpr(PACKS):
                dv = _unpack(dpk[p])
                if const_expr(has_prefix):
                    pr = _unpack(pv[p])
                    dv = (dv[0] + pr[0], dv[1] + pr[1])
                q = Vec.from_elements([pk_bf16(dv[0][i], dv[1][i]) for i in range_constexpr(4)], fx.Int32)
                upk.append(q)
                u.append(_unpack(q))
            ssu, dotu, bu = zero4, zero4, zero4
            for p in range_constexpr(PACKS):
                ssu = _dot(u[p], u[p], ssu)
                dotu = _dot(u[p], w1[p], dotu)
                bu = _dot(u[p], mix_b[p], bu)
            ssu, dotu, bu = wave_sums_lane63([_hsum(ssu), _hsum(dotu), _hsum(bu)])
            share([ssu, dotu, bu, sbb], PART_POST, 4, 1)
            ssu, dotu, bu, sbb = [_wave_sum(l_part, PART_POST + i) for i in range(4)]
            lp = dotu * rsq(ssu * inv_h + eps)
            m = (mb > lp).select(mb, lp)
            alpha = exp2((mb - m) * LOG2E)
            sp = exp2((lp - m) * LOG2E)
            inv = fx.Float32(1.0) / (alpha * den_b + sp)
            ca, cs = alpha * inv, sp * inv
            if const_expr(out_norm):
                ssm = ca * ca * sbb + fx.Float32(2.0) * ca * cs * bu + cs * cs * ssu
                rstd = rsq(ssm * inv_h + i32_oeps.bitcast(fx.Float32))
                ca, cs = ca * rstd, cs * rstd
            orow = at(arg_out + fx.Int64(row) * ROW_B, ROW_B)
            for p in range_constexpr(PACKS):
                lo = mix_b[p][0] * ca + u[p][0] * cs
                hi = mix_b[p][1] * ca + u[p][1] * cs
                if const_expr(out_norm):
                    w_out = _unpack(wo_[p])
                    lo, hi = lo * w_out[0], hi * w_out[1]
                opk = Vec.from_elements([pk_bf16(lo[i], hi[i]) for i in range_constexpr(4)], fx.Int32)
                buffer_ops.buffer_store(opk, orow, off[p])
            pout = at(arg_pout + fx.Int64(row) * fx.Int64(i32_spout) * 2, ROW_B)
            for p in range_constexpr(PACKS):  # nothing waits for these
                buffer_ops.buffer_store(upk[p], pout, off[p])
                buffer_ops.buffer_store(upk[p], bank, i32_widx * (i32_sbr // 2) + off[p], mask=i32_widx >= 0)
                buffer_ops.buffer_store(empty, rs_mine, addrs[p] // 4, cache_modifier=SYS)

        if row < i32_m:
            # the input leaves first, beside the counter and the peers' addresses
            xrow = at(arg_x + fx.Int64(row) * ROW_B, ROW_B)
            xp = [pack(xrow, (tx + p * NC) * 4, tx < NC) for p in range_constexpr(PACKS)]
            fx.rocdl.sched_barrier(0)
            cr = at(arg_cnt, MAX_ROWS * 4)
            e = fx.Int32(buffer_ops.buffer_load(cr, row, vec_width=1, dtype=fx.Int32, is_scalar=True))
            bs = load_ptrs(arg_bufs)
            if tl < 2:
                smem.cnt.ptr[tl] = fx.Int32(0)
            # every wave holds the call counter before it reports anything: the counter moves on once all have reported
            fx.rocdl.s_waitcnt(lgkmcnt=0)
            fx.gpu.barrier()
            par = e & 1

            def slot32(phase, src):
                """Byte offset of the (row, src) packet slice in a mailbox set of ``phase`` (0, 1)."""
                return (((phase * 2 + par) * MAX_ROWS + row) * WORLD + src) * SLICE_B

            mine = sel8(i32_me, bs)
            rs_mine = at(mine, BUF_BYTES)
            if tx >= NC:
                exchange(xrow, bs, mine, rs_mine, slot32)
            else:
                compute(xp, bs, cr, e, rs_mine, slot32)

    @flyc.jit
    def launch(
        i32_m: fx.Int32, i32_me: fx.Int32, arg_x: fx.Int64, arg_bufs: fx.Int64, arg_cnt: fx.Int64,
        arg_pre: fx.Int64, i32_spre: fx.Int32, arg_pout: fx.Int64, i32_spout: fx.Int32, arg_bank: fx.Int64,
        i32_sbm: fx.Int32, i32_sbr: fx.Int32, i32_nb: fx.Int32, i32_widx: fx.Int32, arg_nw: fx.Int64,
        arg_qk: fx.Int64, arg_ow: fx.Int64, arg_out: fx.Int64, i32_eps: fx.Int32, i32_oeps: fx.Int32,
        arg_pair: fx.Int64, i32_groups: fx.Int32, stream: fx.Stream,
    ):
        kernel(i32_me, arg_x, arg_bufs, arg_cnt, arg_pre, i32_spre, arg_pout, i32_spout, arg_bank, i32_sbm,
               i32_sbr, i32_m, i32_widx, arg_nw, arg_qk, arg_ow, arg_out, i32_eps, i32_oeps, arg_pair).launch(
            grid=(fx.Int64(i32_groups), 1, 1), block=(block, 1, 1), stream=stream)

    launch.kernel_name = name
    launch.compile_hints = PRELOAD_HINTS
    return launch
