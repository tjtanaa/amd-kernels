# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the amd-kernels project
"""Second read of the rows whose first pass (``kernel.py: stream``) kept fewer than 2048 or more than CAP keys (gfx950, FlyDSL).

A row's list in LDS holds every logit at or above the row's limit, ascending in position. When the next half chunk would not fit,
the list is cut to its exact 2048 best (ties to the smaller position) and the limit rises to just above the worst of them: a later
logit only matters if it is larger. The list cannot overflow, so one read is enough whatever the logits are. The limit it starts
from only saves cuts: a row that kept too many starts from its first limit, a row that kept too few from the looser one of the
sample (about 16K keys above it), and only if that is still too high the row is read once more without a limit.

Rows whose limit is NaN hold NaN logits; they keep their count and go to the radix of ``select.py``.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr.primitive import range_constexpr

from amd_kernels.common import buffer_ops
from amd_kernels.warm_up import launcher

from .kernel import (HSZA, I64, CAP, INT_MIN, KMAXV, NBIN, NUM_REC, F, I, K, _ballot, _blk_reduce, _float_to_key, _hist_add, _key_to_float,
                     _lane_prefix, _lsr, _popc, _readlane, _scan_hist, _sts, _uniform, _wave_scan, _zero_hist)

LIST = 7168  # entries of a row's list; at least K + half a chunk, at most CAP


@launcher
def compile_repair(NT=512, V=4, NC_ST=2):
    NW = NT // 64
    CH = NT * 4 * V
    SW = V * 256
    PER = LIST // NT
    H = V // 2  # loads of 4 scores a lane in one half chunk

    @fx.struct
    class Shared:
        lkey: fx.Array[fx.Int32, LIST + 64]
        lidx: fx.Array[fx.Int32, LIST + 64]
        hist: fx.Array[fx.Int32, HSZA]
        wc: fx.Array[fx.Int32, PER * NW + 64]
        wred: fx.Array[fx.Int32, 64]
        cbuf: fx.Array[fx.Int32, 32]

    @flyc.kernel(known_block_size=[NT, 1, 1])
    def k2r(arg_lg: fx.Int64, arg_ks: fx.Int64, arg_ke: fx.Int64, arg_meta: fx.Int64, arg_cnt: fx.Int64, arg_cand: fx.Int64,
            i64_stride: fx.Int64, i32_cstride: fx.Int32):
        tx = fx.thread_idx.x
        lane = tx % 64
        wave = _uniform(tx // 64)
        row = I(fx.block_idx.x)
        smem = fx.SharedAllocator().allocate(Shared).peek()
        ks = _uniform(buffer_ops.buffer_load(buffer_ops.create_buffer_resource_from_addr(arg_ks), row, vec_width=1, dtype=I))
        ke = _uniform(buffer_ops.buffer_load(buffer_ops.create_buffer_resource_from_addr(arg_ke), row, vec_width=1, dtype=I))
        meta = fx.Vector(buffer_ops.buffer_load(buffer_ops.create_buffer_resource_from_addr(arg_meta), row * 4, vec_width=2, dtype=I))
        cnt_r = buffer_ops.create_buffer_resource_from_addr(arg_cnt)
        cnt0 = _uniform(buffer_ops.buffer_load(cnt_r, row, vec_width=1, dtype=I))
        thr = _uniform(I(meta[0]))
        L = ke - ks
        is_nan = (thr & 0x7FFFFFFF) > 0x7F800000
        good = (L <= CAP) | ((cnt0 >= K) & (cnt0 <= CAP)) | is_nan
        thr0 = _uniform((cnt0 < K).select(I(meta[1]), thr))
        ks_al = ks & I(-64)
        rsrc = buffer_ops.create_buffer_resource_from_addr(arg_lg + I64(row) * i64_stride * 4, num_records_bytes=i64_stride * 4)
        nit = (ke - ks_al + (CH - 1)) // CH
        wlen = L.bitcast(fx.Uint32)

        def place(v):
            # a half chunk is contiguous over the waves: the list stays ascending
            return (v // H) * (CH // 2) + wave * (SW // 2) + ((v % H) * 64 + lane) * 4

        def load_chunk(i, ok):
            return [buffer_ops.buffer_load(rsrc, ks_al + i * CH + place(v), vec_width=4, dtype=F,
                                           cache_modifier=NC_ST, mask=ok) for v in range_constexpr(V)]

        def cut(N):
            """Keep the exact K best of the first N > K entries in place, in order; the key of the worst one."""
            keys, idxs = [], []
            for q in range_constexpr(PER):
                ok = (q * NT + tx) < N
                keys.append(ok.select(_float_to_key(I(smem.lkey.ptr[q * NT + tx]).bitcast(F)), I(INT_MIN)))
                idxs.append(I(smem.lidx.ptr[q * NT + tx]))
            lmax = keys[0]
            lmin = (keys[0] == INT_MIN).select(I(KMAXV), keys[0])
            for q in range_constexpr(1, PER):
                lmax = fx.max(lmax, keys[q])
                lmin = fx.min(lmin, (keys[q] == INT_MIN).select(I(KMAXV), keys[q]))
            kmax, kmin = _blk_reduce(smem, wave, NW, [lmax, lmin], ["max", "min"])
            bl = I(32) - I(fx.math.ctlz((kmax - kmin) | 1).to(I))

            def do_round(sh, P, Rprev, need_r, first_round):
                _zero_hist(smem, tx, NT)
                fx.gpu.barrier()
                for q in range_constexpr(PER):
                    dd = keys[q] - kmin
                    member = keys[q] != INT_MIN
                    if not first_round:
                        member = member & (_lsr(dd, P) == Rprev)
                    _hist_add(smem, member.select(_lsr(dd, sh) - (Rprev << (P - sh)), I(NBIN) + lane), I(1))
                fx.gpu.barrier()
                r = _scan_hist(smem, lane, need_r)
                fx.gpu.barrier()
                return r

            sh0 = fx.max(bl - 12, I(0))
            b0, a0, p0 = do_round(sh0, bl, I(0), I(K), True)
            r0 = _uniform(b0)
            need = _uniform(I(K) - a0)
            sh = sh0
            if sh0 != 0:
                sh1 = fx.max(sh0 - 12, I(0))
                b1, a1, p1 = do_round(sh1, sh0, r0, need, False)
                r0 = _uniform((r0 << (sh0 - sh1)) + b1)
                need = _uniform(need - a1)
                sh = sh1
            if sh != 0:
                b2, a2, p2 = do_round(I(0), sh, r0, need, False)
                r0 = _uniform((r0 << sh) + b2)
                need = _uniform(need - a2)
            kt = _uniform(kmin + r0)
            mgs, mes = [], []
            for q in range_constexpr(PER):
                mg = _ballot(keys[q] > kt)
                me = _ballot(keys[q] == kt)
                mgs.append(mg)
                mes.append(me)
                _sts(smem.wc, q * NW + wave, _popc(mg) + (_popc(me) << 16))
            fx.gpu.barrier()
            incl_c = []
            carry = I(0)
            for ch in range_constexpr((PER * NW + 63) // 64):
                vch = (I(lane) + 64 * ch < PER * NW).select(I(smem.wc.ptr[lane + 64 * ch]), I(0))
                ich = _wave_scan(vch, "add") + carry
                incl_c.append(ich)
                carry = _readlane(ich, 63)
            for q in range_constexpr(PER):
                f = q * NW + wave
                fm1 = fx.max(f - 1, I(0))
                pfx = _readlane(incl_c[0], fx.min(fm1, I(63)))
                for ch in range_constexpr(1, len(incl_c)):
                    pfx = (fm1 >= 64 * ch).select(_readlane(incl_c[ch], fx.min(fx.max(fm1 - 64 * ch, I(0)), I(63))), pfx)
                pk = (f == 0).select(I(0), pfx)
                gb = (pk & 0xFFFF) + _lane_prefix(mgs[q])
                eb = ((pk >> 16) & 0xFFFF) + _lane_prefix(mes[q])
                keep = (keys[q] > kt) | ((keys[q] == kt) & (eb < need))
                pos = keep.select(gb + fx.min(eb, need), I(LIST) + lane)
                _sts(smem.lidx, pos, idxs[q])
                _sts(smem.lkey, pos, _key_to_float(keys[q]).bitcast(I))
            fx.gpu.barrier()
            return kt

        def exchange(slot, count):
            """(entries of the waves before this one, of all waves)"""
            if lane == 0:
                _sts(smem.cbuf, slot + wave, count)
            fx.gpu.barrier()
            pref = I(0)
            tot = I(0)
            for w in range_constexpr(NW):
                cw = _uniform(smem.cbuf.ptr[slot + w])
                pref = pref + (wave > w).select(cw, I(0))
                tot = tot + cw
            return _uniform(pref), _uniform(tot)

        def hits(xs, thr):
            n = I(0)
            for x in xs:
                n = n + _popc(_ballot(x >= thr))
            return n

        if ~good:
            for att, st in range(0, 2, 1, init=[I(0), thr0]):
                a_run = _uniform(st[0])
                a_thr = _uniform(st[1])
                if (I(att) == 0) | ((a_run < K) & (L > a_run) & (L > K)):
                    for i, state in range(0, nit, 1, init=load_chunk(I(0), nit > 0) + [I(0), a_thr]):
                        cur = [fx.Vector(state[v]) for v in range_constexpr(V)]
                        c_run = _uniform(state[V])
                        c_thr = _uniform(state[V + 1])
                        nxt = load_chunk(I(i) + 1, (I(i) + 1) < nit)
                        base = ks_al + I(i) * CH
                        allx = [F(cur[v][k]) for v in range_constexpr(V) for k in range_constexpr(4)]
                        if (I(i) == 0) | (I(i) == nit - 1):
                            allx = [((base + place(q // 4) + q % 4 - ks).bitcast(fx.Uint32) < wlen).select(allx[q], F(float("nan")))
                                    for q in range_constexpr(V * 4)]
                        for h in range_constexpr(2):
                            xs = allx[h * H * 4 : (h + 1) * H * 4]
                            pref, tot = exchange(h * 16, hits(xs, c_thr.bitcast(F)))
                            if c_run + tot > LIST:
                                fx.gpu.barrier()
                                kt = cut(c_run)
                                c_run = I(K)
                                c_thr = _uniform(_key_to_float(kt + 1).bitcast(I))
                                pref, tot = exchange(h * 16, hits(xs, c_thr.bitcast(F)))
                            runv = c_run + pref
                            for v in range_constexpr(H):
                                hv = [xs[v * 4 + k] >= c_thr.bitcast(F) for k in range_constexpr(4)]
                                cl = I(0)
                                for k in range_constexpr(4):
                                    cl = cl + hv[k].select(I(1), I(0))
                                incl = _wave_scan(cl, "add")
                                pos = runv + incl - cl
                                for k in range_constexpr(4):
                                    wp = hv[k].select(pos, I(LIST) + lane)
                                    _sts(smem.lidx, wp, base + place(h * H + v) + k)
                                    _sts(smem.lkey, wp, xs[v * 4 + k].bitcast(I))
                                    pos = pos + hv[k].select(I(1), I(0))
                                runv = runv + _readlane(incl, 63)
                            c_run = c_run + tot
                        res = yield [nxt[v] for v in range_constexpr(V)] + [c_run, c_thr]
                    a_run = _uniform(res[V])
                att_res = yield [a_run, F(float("-inf")).bitcast(I)]
            run = _uniform(att_res[0])
            fx.gpu.barrier()
            if tx == 0:
                buffer_ops.buffer_store(run, cnt_r, row)
            cand_r = buffer_ops.create_buffer_resource_from_addr(arg_cand, num_records_bytes=NUM_REC)
            for c in range(0, (run + (NT - 1)) // NT, 1):
                j = tx + NT * I(c)
                buffer_ops.buffer_store(fx.Vector.from_elements([I(smem.lidx.ptr[j]), I(smem.lkey.ptr[j])], dtype=I), cand_r,
                                        (row * i32_cstride + j) * 2, mask=j < run)

    @flyc.jit
    def launch(arg_lg: fx.Int64, arg_ks: fx.Int64, arg_ke: fx.Int64, arg_meta: fx.Int64, arg_cnt: fx.Int64, arg_cand: fx.Int64,
               i64_stride: fx.Int64, i32_cstride: fx.Int32, rows: fx.Int32, stream: fx.Stream):
        k2r(arg_lg, arg_ks, arg_ke, arg_meta, arg_cnt, arg_cand, i64_stride, i32_cstride).launch(
            grid=(I64(rows), 1, 1), block=(NT, 1, 1), stream=stream)

    return launch
