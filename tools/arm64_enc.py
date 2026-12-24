"""ARMv8.0-A machine-code encoder for freedom.ssm.

Pure Python, no external tools or assembler required. All encodings target
ARMv8.0-A (no LSE, no SVE, no dotprod) so output runs on Raspberry Pi 4 and
every 64-bit ARM Linux CPU.
"""

# Condition codes (ARMv8 architecture manual C1.2.4)
EQ, NE = 0, 1
CS, CC = 2, 3
HS, LO = 2, 3
MI, PL = 4, 5
VS, VC = 6, 7
HI, LS = 8, 9
GE, LT = 10, 11
GT, LE = 12, 13
AL, NV = 14, 15

XZR = 31
SP = 31
LR = 30
FP = 29


def _u32(v):
    return v & 0xFFFFFFFF


def _sbits(v, n):
    lo = -(1 << (n - 1))
    hi = (1 << (n - 1)) - 1
    if not (lo <= v <= hi):
        raise ValueError(f"signed imm {v} does not fit in {n} bits")
    return v & ((1 << n) - 1)


def _ubits(v, n):
    if not (0 <= v < (1 << n)):
        raise ValueError(f"unsigned imm {v} does not fit in {n} bits")
    return v


def _is_power_of_2(x):
    return x > 0 and (x & (x - 1)) == 0


def encode_log_imm(val, width=64):
    """Encode a 32/64-bit logical bitmask immediate as (N, immr, imms), or None."""
    if width == 32:
        val &= 0xFFFFFFFF
        if val == 0 or val == 0xFFFFFFFF:
            return None
        val |= val << 32
    else:
        val &= 0xFFFFFFFFFFFFFFFF
        if val == 0 or val == 0xFFFFFFFFFFFFFFFF:
            return None

    # Find smallest repeating element size (2, 4, 8, 16, 32, 64)
    size = 64
    while size > 2:
        half = size >> 1
        mask = (1 << half) - 1
        if ((val >> half) & mask) == (val & mask):
            # Verify entire 64-bit word repeats with period `half`
            ok = True
            for i in range(half, 64, half):
                if ((val >> i) & mask) != (val & mask):
                    ok = False
                    break
            if ok:
                size = half
                continue
        break

    elem = val & ((1 << size) - 1)
    if elem == 0 or elem == (1 << size) - 1:
        return None

    # Count trailing zeros to see if wrapped around
    tz = (elem & -elem).bit_length() - 1
    rot = elem >> tz
    ones_lo = ((rot + 1) & -(rot + 1)).bit_length() - 1
    if (rot + 1) == (1 << ones_lo):
        # Contiguous run of ones starting at bit tz (no wrap)
        immr = (-tz) & (size - 1)
        imms_ones = ones_lo - 1
    else:
        # Wrapped run: invert to find contiguous zeros
        inv = elem ^ ((1 << size) - 1)
        tz0 = (inv & -inv).bit_length() - 1
        rot0 = inv >> tz0
        zeros_lo = ((rot0 + 1) & -(rot0 + 1)).bit_length() - 1
        if (rot0 + 1) != (1 << zeros_lo):
            return None
        # Leading ones end at tz0 - 1; after rotating right by (tz0 + zeros_lo),
        # the ones start at bit 0.
        r = (tz0 + zeros_lo) & (size - 1)
        immr = (-r) & (size - 1)
        imms_ones = (size - zeros_lo) - 1

    # Verify reconstruction
    ones = (1 << (imms_ones + 1)) - 1
    check = ((ones >> immr) | (ones << (size - immr))) & ((1 << size) - 1)
    if check != elem:
        return None

    if size == 64:
        N = 1
        imms = imms_ones
    else:
        N = 0
        imms = ((~(size * 2 - 1)) & 0x3F) | imms_ones
    return (N, immr, imms)


# ---- System / hints / barriers ---------------------------------------

def nop():
    return 0xD503201F


def yield_():
    return 0xD503203F


def isb():
    return 0xD5033FDF


def dmb_ish():
    return 0xD5033BBF


def dmb_ishst():
    return 0xD5033ABF


def dmb_ishld():
    return 0xD50339BF


def svc(imm=0):
    return 0xD4000001 | (_ubits(imm, 16) << 5)


def brk(imm=0):
    return 0xD4200000 | (_ubits(imm, 16) << 5)


# System registers: (op0, op1, CRn, CRm, op2)
SYS_NZCV = (3, 3, 4, 2, 0)
SYS_FPCR = (3, 3, 4, 4, 0)
SYS_FPSR = (3, 3, 4, 4, 1)
SYS_TPIDR_EL0 = (3, 3, 13, 0, 2)
SYS_CNTVCT_EL0 = (3, 3, 14, 0, 2)
SYS_CNTFRQ_EL0 = (3, 3, 14, 0, 0)


def mrs(rt, sysreg):
    op0, op1, crn, crm, op2 = sysreg
    return 0xD5200000 | ((op0 & 3) << 19) | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | rt


def msr(sysreg, rt):
    op0, op1, crn, crm, op2 = sysreg
    return 0xD5000000 | ((op0 & 3) << 19) | (op1 << 16) | (crn << 12) | (crm << 8) | (op2 << 5) | rt


# ---- Move wide / immediates ------------------------------------------

def movz(rd, imm16, shift=0, sf=1):
    hw = shift // 16
    return (sf << 31) | 0x52800000 | (hw << 21) | (_ubits(imm16, 16) << 5) | rd


def movn(rd, imm16, shift=0, sf=1):
    hw = shift // 16
    return (sf << 31) | 0x12800000 | (hw << 21) | (_ubits(imm16, 16) << 5) | rd


def movk(rd, imm16, shift=0, sf=1):
    hw = shift // 16
    return (sf << 31) | 0x72800000 | (hw << 21) | (_ubits(imm16, 16) << 5) | rd


def mov_imm(rd, val, sf=1):
    """Return list of ARM64 instructions loading constant `val` into rd."""
    if sf == 0:
        val &= 0xFFFFFFFF
        if val == 0:
            return [movz(rd, 0, 0, 0)]
        li = encode_log_imm(val, 32)
        if li is not None and (val & 0xFFFF) != 0 and (val & 0xFFFF0000) != 0:
            # Prefer movz/movn if 1 insn
            pass
        lo, hi = val & 0xFFFF, (val >> 16) & 0xFFFF
        if hi == 0:
            return [movz(rd, lo, 0, 0)]
        if lo == 0:
            return [movz(rd, hi, 16, 0)]
        if hi == 0xFFFF:
            return [movn(rd, (~lo) & 0xFFFF, 0, 0)]
        if lo == 0xFFFF:
            return [movn(rd, (~hi) & 0xFFFF, 16, 0)]
        if li is not None:
            return [orr_imm(rd, XZR, val, 0)]
        return [movz(rd, lo, 0, 0), movk(rd, hi, 16, 0)]

    val &= 0xFFFFFFFFFFFFFFFF
    hw = [(val >> (16 * i)) & 0xFFFF for i in range(4)]
    nz = [i for i in range(4) if hw[i] != 0]
    if not nz:
        return [movz(rd, 0, 0, 1)]
    if len(nz) == 1:
        i = nz[0]
        return [movz(rd, hw[i], i * 16, 1)]
    nf = [i for i in range(4) if hw[i] != 0xFFFF]
    if not nf:
        return [movn(rd, 0, 0, 1)]
    if len(nf) == 1:
        i = nf[0]
        return [movn(rd, (~hw[i]) & 0xFFFF, i * 16, 1)]
    li = encode_log_imm(val, 64)
    if li is not None:
        return [orr_imm(rd, XZR, val, 1)]
    if len(nf) < len(nz):
        first = nf[0]
        out = [movn(rd, (~hw[first]) & 0xFFFF, first * 16, 1)]
        for i in nf[1:]:
            out.append(movk(rd, hw[i], i * 16, 1))
        return out
    first = nz[0]
    out = [movz(rd, hw[first], first * 16, 1)]
    for i in nz[1:]:
        out.append(movk(rd, hw[i], i * 16, 1))
    return out


# ---- Data processing - immediate -------------------------------------

def add_imm(rd, rn, imm12, shift=0, sf=1, s=0):
    sh = 1 if shift == 12 else 0
    return (sf << 31) | (s << 29) | 0x11000000 | (sh << 22) | (_ubits(imm12, 12) << 10) | (rn << 5) | rd


def sub_imm(rd, rn, imm12, shift=0, sf=1, s=0):
    sh = 1 if shift == 12 else 0
    return (sf << 31) | (s << 29) | 0x51000000 | (sh << 22) | (_ubits(imm12, 12) << 10) | (rn << 5) | rd


def adds_imm(rd, rn, imm12, shift=0, sf=1):
    return add_imm(rd, rn, imm12, shift, sf, s=1)


def subs_imm(rd, rn, imm12, shift=0, sf=1):
    return sub_imm(rd, rn, imm12, shift, sf, s=1)


def cmp_imm(rn, imm12, sf=1):
    if imm12 < 0:
        return adds_imm(XZR, rn, -imm12, sf=sf)
    return subs_imm(XZR, rn, imm12, sf=sf)


def cmn_imm(rn, imm12, sf=1):
    return adds_imm(XZR, rn, imm12, sf=sf)


def _log_imm_op(opc, rd, rn, val, sf=1):
    width = 64 if sf else 32
    enc = encode_log_imm(val, width)
    if enc is None:
        raise ValueError(f"cannot encode logical immediate {val:#x} for width {width}")
    N, immr, imms = enc
    return (sf << 31) | (opc << 29) | 0x12000000 | (N << 22) | (immr << 16) | (imms << 10) | (rn << 5) | rd


def and_imm(rd, rn, val, sf=1):
    return _log_imm_op(0, rd, rn, val, sf)


def orr_imm(rd, rn, val, sf=1):
    return _log_imm_op(1, rd, rn, val, sf)


def eor_imm(rd, rn, val, sf=1):
    return _log_imm_op(2, rd, rn, val, sf)


def ands_imm(rd, rn, val, sf=1):
    return _log_imm_op(3, rd, rn, val, sf)


def tst_imm(rn, val, sf=1):
    return ands_imm(XZR, rn, val, sf)


# ---- Data processing - register --------------------------------------

def _addsub_reg(op, s, rd, rn, rm, shift=0, imm6=0, sf=1):
    # shift: 0=LSL, 1=LSR, 2=ASR
    return (sf << 31) | (op << 30) | (s << 29) | 0x0B000000 | (shift << 22) | (rm << 16) | (_ubits(imm6, 6) << 10) | (rn << 5) | rd


def add_reg(rd, rn, rm, sf=1, shift=0, imm6=0):
    return _addsub_reg(0, 0, rd, rn, rm, shift, imm6, sf)


def adds_reg(rd, rn, rm, sf=1, shift=0, imm6=0):
    return _addsub_reg(0, 1, rd, rn, rm, shift, imm6, sf)


def sub_reg(rd, rn, rm, sf=1, shift=0, imm6=0):
    return _addsub_reg(1, 0, rd, rn, rm, shift, imm6, sf)


def subs_reg(rd, rn, rm, sf=1, shift=0, imm6=0):
    return _addsub_reg(1, 1, rd, rn, rm, shift, imm6, sf)


def cmp_reg(rn, rm, sf=1, shift=0, imm6=0):
    return subs_reg(XZR, rn, rm, sf, shift, imm6)


def cmn_reg(rn, rm, sf=1):
    return adds_reg(XZR, rn, rm, sf)


def neg_reg(rd, rm, sf=1):
    return sub_reg(rd, XZR, rm, sf)


def negs_reg(rd, rm, sf=1):
    return subs_reg(rd, XZR, rm, sf)


def _addsub_ext(op, s, rd, rn, rm, option=3, imm3=0, sf=1):
    # option: 0=UXTB,1=UXTH,2=UXTW,3=UXTX,4=SXTB,5=SXTH,6=SXTW,7=SXTX
    return (sf << 31) | (op << 30) | (s << 29) | 0x0B200000 | (rm << 16) | (option << 13) | (_ubits(imm3, 3) << 10) | (rn << 5) | rd


def add_ext(rd, rn, rm, option=3, imm3=0, sf=1):
    return _addsub_ext(0, 0, rd, rn, rm, option, imm3, sf)


def adc(rd, rn, rm, sf=1, s=0):
    return (sf << 31) | (s << 29) | 0x1A000000 | (rm << 16) | (rn << 5) | rd


def adcs(rd, rn, rm, sf=1):
    return adc(rd, rn, rm, sf, s=1)


def sbc(rd, rn, rm, sf=1, s=0):
    return (sf << 31) | (1 << 30) | (s << 29) | 0x1A000000 | (rm << 16) | (rn << 5) | rd


def sbcs(rd, rn, rm, sf=1):
    return sbc(rd, rn, rm, sf, s=1)


def _log_reg(opc, N, rd, rn, rm, shift=0, imm6=0, sf=1):
    return (sf << 31) | (opc << 29) | 0x0A000000 | (shift << 22) | (N << 21) | (rm << 16) | (_ubits(imm6, 6) << 10) | (rn << 5) | rd


def and_reg(rd, rn, rm, sf=1, shift=0, imm6=0):
    return _log_reg(0, 0, rd, rn, rm, shift, imm6, sf)


def bic_reg(rd, rn, rm, sf=1, shift=0, imm6=0):
    return _log_reg(0, 1, rd, rn, rm, shift, imm6, sf)


def orr_reg(rd, rn, rm, sf=1, shift=0, imm6=0):
    return _log_reg(1, 0, rd, rn, rm, shift, imm6, sf)


def orn_reg(rd, rn, rm, sf=1, shift=0, imm6=0):
    return _log_reg(1, 1, rd, rn, rm, shift, imm6, sf)


def eor_reg(rd, rn, rm, sf=1, shift=0, imm6=0):
    return _log_reg(2, 0, rd, rn, rm, shift, imm6, sf)


def eon_reg(rd, rn, rm, sf=1, shift=0, imm6=0):
    return _log_reg(2, 1, rd, rn, rm, shift, imm6, sf)


def ands_reg(rd, rn, rm, sf=1, shift=0, imm6=0):
    return _log_reg(3, 0, rd, rn, rm, shift, imm6, sf)


def bics_reg(rd, rn, rm, sf=1, shift=0, imm6=0):
    return _log_reg(3, 1, rd, rn, rm, shift, imm6, sf)


def tst_reg(rn, rm, sf=1):
    return ands_reg(XZR, rn, rm, sf)


def mov_reg(rd, rm, sf=1):
    return orr_reg(rd, XZR, rm, sf)


def mov_sp(rd, rn):
    return add_imm(rd, rn, 0, sf=1)


def mvn_reg(rd, rm, sf=1):
    return orn_reg(rd, XZR, rm, sf)


# ---- Bitfield / shifts / bitops --------------------------------------

def _bitfield(opc, rd, rn, immr, imms, sf=1):
    N = sf
    return (sf << 31) | (opc << 29) | 0x13000000 | (N << 22) | ((immr & 0x3F) << 16) | ((imms & 0x3F) << 10) | (rn << 5) | rd


def sbfm(rd, rn, immr, imms, sf=1):
    return _bitfield(0, rd, rn, immr, imms, sf)


def bfm(rd, rn, immr, imms, sf=1):
    return _bitfield(1, rd, rn, immr, imms, sf)


def ubfm(rd, rn, immr, imms, sf=1):
    return _bitfield(2, rd, rn, immr, imms, sf)


def lsl_imm(rd, rn, shift, sf=1):
    bits = 64 if sf else 32
    s = shift & (bits - 1)
    if s == 0:
        return mov_reg(rd, rn, sf)
    return ubfm(rd, rn, (-s) % bits, bits - 1 - s, sf)


def lsr_imm(rd, rn, shift, sf=1):
    bits = 64 if sf else 32
    s = shift & (bits - 1)
    if s == 0:
        return mov_reg(rd, rn, sf)
    return ubfm(rd, rn, s, bits - 1, sf)


def asr_imm(rd, rn, shift, sf=1):
    bits = 64 if sf else 32
    s = shift & (bits - 1)
    if s == 0:
        return mov_reg(rd, rn, sf)
    return sbfm(rd, rn, s, bits - 1, sf)


def ubfx(rd, rn, lsb, width, sf=1):
    return ubfm(rd, rn, lsb, lsb + width - 1, sf)


def sbfx(rd, rn, lsb, width, sf=1):
    return sbfm(rd, rn, lsb, lsb + width - 1, sf)


def bfi(rd, rn, lsb, width, sf=1):
    bits = 64 if sf else 32
    return bfm(rd, rn, (-lsb) % bits, width - 1, sf)


def bfxil(rd, rn, lsb, width, sf=1):
    return bfm(rd, rn, lsb, lsb + width - 1, sf)


def sxtb(rd, rn, sf=1):
    return sbfm(rd, rn, 0, 7, sf)


def sxth(rd, rn, sf=1):
    return sbfm(rd, rn, 0, 15, sf)


def sxtw(rd, rn):
    return sbfm(rd, rn, 0, 31, 1)


def uxtb(rd, rn):
    return ubfm(rd, rn, 0, 7, 0)


def uxth(rd, rn):
    return ubfm(rd, rn, 0, 15, 0)


def extr(rd, rn, rm, lsb, sf=1):
    return (sf << 31) | 0x13800000 | (sf << 22) | (rm << 16) | (_ubits(lsb, 6) << 10) | (rn << 5) | rd


def ror_imm(rd, rn, shift, sf=1):
    bits = 64 if sf else 32
    s = shift & (bits - 1)
    if s == 0:
        return mov_reg(rd, rn, sf)
    return extr(rd, rn, rn, s, sf)


def _dp2(opcode, rd, rn, rm, sf=1):
    return (sf << 31) | 0x1AC00000 | (rm << 16) | (opcode << 10) | (rn << 5) | rd


def udiv(rd, rn, rm, sf=1):
    return _dp2(2, rd, rn, rm, sf)


def sdiv(rd, rn, rm, sf=1):
    return _dp2(3, rd, rn, rm, sf)


def lslv(rd, rn, rm, sf=1):
    return _dp2(8, rd, rn, rm, sf)


def lsrv(rd, rn, rm, sf=1):
    return _dp2(9, rd, rn, rm, sf)


def asrv(rd, rn, rm, sf=1):
    return _dp2(10, rd, rn, rm, sf)


def rorv(rd, rn, rm, sf=1):
    return _dp2(11, rd, rn, rm, sf)


def _dp1(opcode, rd, rn, sf=1):
    return (sf << 31) | 0x5AC00000 | (opcode << 10) | (rn << 5) | rd


def rbit(rd, rn, sf=1):
    return _dp1(0, rd, rn, sf)


def rev16(rd, rn, sf=1):
    return _dp1(1, rd, rn, sf)


def rev32(rd, rn):
    return _dp1(2, rd, rn, sf=1)


def rev(rd, rn, sf=1):
    return _dp1(3 if sf else 2, rd, rn, sf)


def clz(rd, rn, sf=1):
    return _dp1(4, rd, rn, sf)


# ---- Multiply --------------------------------------------------------

def madd(rd, rn, rm, ra, sf=1):
    return (sf << 31) | 0x1B000000 | (rm << 16) | (ra << 10) | (rn << 5) | rd


def msub(rd, rn, rm, ra, sf=1):
    return (sf << 31) | 0x1B008000 | (rm << 16) | (ra << 10) | (rn << 5) | rd


def mul(rd, rn, rm, sf=1):
    return madd(rd, rn, rm, XZR, sf)


def smulh(rd, rn, rm):
    return 0x9B407C00 | (rm << 16) | (rn << 5) | rd


def umulh(rd, rn, rm):
    return 0x9BC07C00 | (rm << 16) | (rn << 5) | rd


def smull(rd, rn, rm):
    return 0x9B207C00 | (rm << 16) | (rn << 5) | rd


def umull(rd, rn, rm):
    return 0x9BA07C00 | (rm << 16) | (rn << 5) | rd


# ---- Conditional select / compare ------------------------------------

def _csel(op, op2, rd, rn, rm, cond, sf=1):
    return (sf << 31) | (op << 30) | 0x1A800000 | (rm << 16) | (cond << 12) | (op2 << 10) | (rn << 5) | rd


def csel(rd, rn, rm, cond, sf=1):
    return _csel(0, 0, rd, rn, rm, cond, sf)


def csinc(rd, rn, rm, cond, sf=1):
    return _csel(0, 1, rd, rn, rm, cond, sf)


def csinv(rd, rn, rm, cond, sf=1):
    return _csel(1, 0, rd, rn, rm, cond, sf)


def csneg(rd, rn, rm, cond, sf=1):
    return _csel(1, 1, rd, rn, rm, cond, sf)


def cset(rd, cond, sf=1):
    return csinc(rd, XZR, XZR, cond ^ 1, sf)


def csetm(rd, cond, sf=1):
    return csinv(rd, XZR, XZR, cond ^ 1, sf)


# ---- Branches --------------------------------------------------------

def b(off_bytes):
    if off_bytes & 3:
        raise ValueError(f"unaligned branch offset {off_bytes}")
    return 0x14000000 | _sbits(off_bytes >> 2, 26)


def bl(off_bytes):
    if off_bytes & 3:
        raise ValueError(f"unaligned bl offset {off_bytes}")
    return 0x94000000 | _sbits(off_bytes >> 2, 26)


def b_cond(cond, off_bytes):
    if off_bytes & 3:
        raise ValueError(f"unaligned b.cond offset {off_bytes}")
    return 0x54000000 | (_sbits(off_bytes >> 2, 19) << 5) | (cond & 15)


def cbz(rt, off_bytes, sf=1):
    return (sf << 31) | 0x34000000 | (_sbits(off_bytes >> 2, 19) << 5) | rt


def cbnz(rt, off_bytes, sf=1):
    return (sf << 31) | 0x35000000 | (_sbits(off_bytes >> 2, 19) << 5) | rt


def tbz(rt, bit, off_bytes):
    b5 = (bit >> 5) & 1
    b40 = bit & 31
    return (b5 << 31) | 0x36000000 | (b40 << 19) | (_sbits(off_bytes >> 2, 14) << 5) | rt


def tbnz(rt, bit, off_bytes):
    b5 = (bit >> 5) & 1
    b40 = bit & 31
    return (b5 << 31) | 0x37000000 | (b40 << 19) | (_sbits(off_bytes >> 2, 14) << 5) | rt


def br(rn):
    return 0xD61F0000 | (rn << 5)


def blr(rn):
    return 0xD63F0000 | (rn << 5)


def ret(rn=LR):
    return 0xD65F0000 | (rn << 5)


def adr(rd, off_bytes):
    imm = _sbits(off_bytes, 21)
    immlo = imm & 3
    immhi = (imm >> 2) & 0x7FFFF
    return 0x10000000 | (immlo << 29) | (immhi << 5) | rd


def adrp(rd, pc_page, target_page):
    imm = (target_page - pc_page) >> 12
    imm = _sbits(imm, 21)
    immlo = imm & 3
    immhi = (imm >> 2) & 0x7FFFF
    return 0x90000000 | (immlo << 29) | (immhi << 5) | rd


# ---- Loads and stores (integer) --------------------------------------

def _ldst_uimm(size, opc, rt, rn, imm=0):
    scale = size
    if imm < 0 or (imm & ((1 << scale) - 1)) or (imm >> scale) > 0xFFF:
        raise ValueError(f"bad uimm {imm} for size {1 << size}")
    return (size << 30) | 0x39000000 | (opc << 22) | ((imm >> scale) << 10) | (rn << 5) | rt


def _ldst_unscaled(size, opc, rt, rn, imm=0):
    return (size << 30) | 0x38000000 | (opc << 22) | (_sbits(imm, 9) << 12) | (rn << 5) | rt


def _ldst_post(size, opc, rt, rn, imm):
    return (size << 30) | 0x38000400 | (opc << 22) | (_sbits(imm, 9) << 12) | (rn << 5) | rt


def _ldst_pre(size, opc, rt, rn, imm):
    return (size << 30) | 0x38000C00 | (opc << 22) | (_sbits(imm, 9) << 12) | (rn << 5) | rt


def _ldst_reg(size, opc, rt, rn, rm, option=3, s=0):
    return (size << 30) | 0x38200800 | (opc << 22) | (rm << 16) | (option << 13) | (s << 12) | (rn << 5) | rt


def _ldst_smart(size, opc, rt, rn, imm=0):
    scale = size
    if 0 <= imm and (imm & ((1 << scale) - 1)) == 0 and (imm >> scale) <= 0xFFF:
        return _ldst_uimm(size, opc, rt, rn, imm)
    return _ldst_unscaled(size, opc, rt, rn, imm)


def ldr(rt, rn, imm=0, sf=1):
    return _ldst_smart(3 if sf else 2, 1, rt, rn, imm)


def str_(rt, rn, imm=0, sf=1):
    return _ldst_smart(3 if sf else 2, 0, rt, rn, imm)


def ldr_post(rt, rn, imm, sf=1):
    return _ldst_post(3 if sf else 2, 1, rt, rn, imm)


def ldr_pre(rt, rn, imm, sf=1):
    return _ldst_pre(3 if sf else 2, 1, rt, rn, imm)


def str_post(rt, rn, imm, sf=1):
    return _ldst_post(3 if sf else 2, 0, rt, rn, imm)


def str_pre(rt, rn, imm, sf=1):
    return _ldst_pre(3 if sf else 2, 0, rt, rn, imm)


def ldrb(rt, rn, imm=0):
    return _ldst_smart(0, 1, rt, rn, imm)


def strb(rt, rn, imm=0):
    return _ldst_smart(0, 0, rt, rn, imm)


def ldrh(rt, rn, imm=0):
    return _ldst_smart(1, 1, rt, rn, imm)


def strh(rt, rn, imm=0):
    return _ldst_smart(1, 0, rt, rn, imm)


def ldrsb(rt, rn, imm=0, sf=1):
    return _ldst_smart(0, 2 if sf else 3, rt, rn, imm)


def ldrsh(rt, rn, imm=0, sf=1):
    return _ldst_smart(1, 2 if sf else 3, rt, rn, imm)


def ldrsw(rt, rn, imm=0):
    return _ldst_smart(2, 2, rt, rn, imm)


def ldrb_post(rt, rn, imm):
    return _ldst_post(0, 1, rt, rn, imm)


def strb_post(rt, rn, imm):
    return _ldst_post(0, 0, rt, rn, imm)


def ldrh_post(rt, rn, imm):
    return _ldst_post(1, 1, rt, rn, imm)


def strh_post(rt, rn, imm):
    return _ldst_post(1, 0, rt, rn, imm)


def ldr_reg(rt, rn, rm, sf=1, s=0):
    return _ldst_reg(3 if sf else 2, 1, rt, rn, rm, 3, s)


def str_reg(rt, rn, rm, sf=1, s=0):
    return _ldst_reg(3 if sf else 2, 0, rt, rn, rm, 3, s)


def ldp(rt1, rt2, rn, imm=0, mode="off", sf=1):
    opc = 2 if sf else 0
    scale = 3 if sf else 2
    imm7 = _sbits(imm >> scale, 7)
    base = {"off": 0x29400000, "post": 0x28C00000, "pre": 0x29C00000}[mode]
    return (opc << 30) | base | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1


def stp(rt1, rt2, rn, imm=0, mode="off", sf=1):
    opc = 2 if sf else 0
    scale = 3 if sf else 2
    imm7 = _sbits(imm >> scale, 7)
    base = {"off": 0x29000000, "post": 0x28800000, "pre": 0x29800000}[mode]
    return (opc << 30) | base | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1


# ---- Atomic / Acquire-Release (ARMv8.0 LL/SC) ------------------------

def ldar(rt, rn, size=3):
    # size: 0=B, 1=H, 2=W, 3=X
    return (size << 30) | 0x08DFFC00 | (rn << 5) | rt


def stlr(rt, rn, size=3):
    return (size << 30) | 0x089FFC00 | (rn << 5) | rt


def ldaxr(rt, rn, size=3):
    return (size << 30) | 0x085FFC00 | (rn << 5) | rt


def stlxr(rs, rt, rn, size=3):
    return (size << 30) | 0x0800FC00 | (rs << 16) | (rn << 5) | rt


# ---- FP / SIMD loads and stores --------------------------------------

def _vldst_uimm(size, opc, rt, rn, imm=0):
    # byte=0(opc=0/1), half=1(0/1), single=2(0/1), double=3(0/1), quad=0(opc=2/3)
    scale = 4 if (opc >= 2) else size
    if imm < 0 or (imm & ((1 << scale) - 1)) or (imm >> scale) > 0xFFF:
        raise ValueError(f"bad v-uimm {imm} for scale {scale}")
    return (size << 30) | 0x3D000000 | (opc << 22) | ((imm >> scale) << 10) | (rn << 5) | rt


def _vldst_unscaled(size, opc, rt, rn, imm=0):
    return (size << 30) | 0x3C000000 | (opc << 22) | (_sbits(imm, 9) << 12) | (rn << 5) | rt


def _vldst_smart(size, opc, rt, rn, imm=0):
    scale = 4 if (opc >= 2) else size
    if 0 <= imm and (imm & ((1 << scale) - 1)) == 0 and (imm >> scale) <= 0xFFF:
        return _vldst_uimm(size, opc, rt, rn, imm)
    return _vldst_unscaled(size, opc, rt, rn, imm)


def ldr_q(vt, rn, imm=0):
    return _vldst_smart(0, 3, vt, rn, imm)


def str_q(vt, rn, imm=0):
    return _vldst_smart(0, 2, vt, rn, imm)


def ldr_d(vt, rn, imm=0):
    return _vldst_smart(3, 1, vt, rn, imm)


def str_d(vt, rn, imm=0):
    return _vldst_smart(3, 0, vt, rn, imm)


def ldr_s(vt, rn, imm=0):
    return _vldst_smart(2, 1, vt, rn, imm)


def str_s(vt, rn, imm=0):
    return _vldst_smart(2, 0, vt, rn, imm)


def ldr_h(vt, rn, imm=0):
    return _vldst_smart(1, 1, vt, rn, imm)


def str_h(vt, rn, imm=0):
    return _vldst_smart(1, 0, vt, rn, imm)


def _vldst_post(size, opc, rt, rn, imm):
    return (size << 30) | 0x3C000400 | (opc << 22) | (_sbits(imm, 9) << 12) | (rn << 5) | rt


def ldr_q_post(vt, rn, imm):
    return _vldst_post(0, 3, vt, rn, imm)


def str_q_post(vt, rn, imm):
    return _vldst_post(0, 2, vt, rn, imm)


def ldr_d_post(vt, rn, imm):
    return _vldst_post(3, 1, vt, rn, imm)


def str_d_post(vt, rn, imm):
    return _vldst_post(3, 0, vt, rn, imm)


def ldr_s_post(vt, rn, imm):
    return _vldst_post(2, 1, vt, rn, imm)


def str_s_post(vt, rn, imm):
    return _vldst_post(2, 0, vt, rn, imm)


def ldr_h_post(vt, rn, imm):
    return _vldst_post(1, 1, vt, rn, imm)


def str_h_post(vt, rn, imm):
    return _vldst_post(1, 0, vt, rn, imm)


def ldr_b_post(vt, rn, imm):
    return _vldst_post(0, 1, vt, rn, imm)


def str_b_post(vt, rn, imm):
    return _vldst_post(0, 0, vt, rn, imm)


def _ldp_q(load, vt1, vt2, rn, imm, mode):
    base = {"off": 0xAD000000, "post": 0xAC800000, "pre": 0xAD800000}[mode]
    return base | (load << 22) | (_sbits(imm >> 4, 7) << 15) | (vt2 << 10) | (rn << 5) | vt1


def ldp_q(vt1, vt2, rn, imm=0, mode="off"):
    return _ldp_q(1, vt1, vt2, rn, imm, mode)


def stp_q(vt1, vt2, rn, imm=0, mode="off"):
    return _ldp_q(0, vt1, vt2, rn, imm, mode)


def ld1r_v(vt, rn, sz, q=1):
    return (q << 30) | 0x0D40C000 | (sz << 10) | (rn << 5) | vt


def ldr_b(vt, rn, imm=0):
    return _vldst_smart(0, 1, vt, rn, imm)


def str_b(vt, rn, imm=0):
    return _vldst_smart(0, 0, vt, rn, imm)


# ---- Scalar Floating-Point -------------------------------------------

def _fp_ftype(is_d):
    return 1 if is_d else 0


def fmov_gp_to_fp(vd, rn, is_d=1):
    # FMOV Sd, Wn (sf=0,ftype=0,rmode=0,op=7) or FMOV Dd, Xn (sf=1,ftype=1,rmode=0,op=7)
    sf = is_d
    ftype = _fp_ftype(is_d)
    return (sf << 31) | 0x1E270000 | (ftype << 22) | (rn << 5) | vd


def fmov_fp_to_gp(rd, vn, is_d=1):
    sf = is_d
    ftype = _fp_ftype(is_d)
    return (sf << 31) | 0x1E260000 | (ftype << 22) | (vn << 5) | rd


def fmov_fp(vd, vn, is_d=1):
    return 0x1E204000 | (_fp_ftype(is_d) << 22) | (vn << 5) | vd


def fadd_s(vd, vn, vm, is_d=0):
    return 0x1E202800 | (_fp_ftype(is_d) << 22) | (vm << 16) | (vn << 5) | vd


def fsub_s(vd, vn, vm, is_d=0):
    return 0x1E203800 | (_fp_ftype(is_d) << 22) | (vm << 16) | (vn << 5) | vd


def fmul_s(vd, vn, vm, is_d=0):
    return 0x1E200800 | (_fp_ftype(is_d) << 22) | (vm << 16) | (vn << 5) | vd


def fdiv_s(vd, vn, vm, is_d=0):
    return 0x1E201800 | (_fp_ftype(is_d) << 22) | (vm << 16) | (vn << 5) | vd


def fmax_s(vd, vn, vm, is_d=0):
    return 0x1E204800 | (_fp_ftype(is_d) << 22) | (vm << 16) | (vn << 5) | vd


def fmin_s(vd, vn, vm, is_d=0):
    return 0x1E205800 | (_fp_ftype(is_d) << 22) | (vm << 16) | (vn << 5) | vd


def fsqrt_s(vd, vn, is_d=0):
    return 0x1E21C000 | (_fp_ftype(is_d) << 22) | (vn << 5) | vd


def fabs_s(vd, vn, is_d=0):
    return 0x1E20C000 | (_fp_ftype(is_d) << 22) | (vn << 5) | vd


def fneg_s(vd, vn, is_d=0):
    return 0x1E214000 | (_fp_ftype(is_d) << 22) | (vn << 5) | vd


def fcmp(vn, vm, is_d=0):
    return 0x1E202000 | (_fp_ftype(is_d) << 22) | (vm << 16) | (vn << 5)


def fccmp(vn, vm, nzcv, cond, is_d=0):
    # when cond holds, compares; otherwise the flags become nzcv
    return 0x1E200400 | (_fp_ftype(is_d) << 22) | (vm << 16) | (cond << 12) | (vn << 5) | nzcv


def fcmp_zero(vn, is_d=0):
    return 0x1E202008 | (_fp_ftype(is_d) << 22) | (vn << 5)


def fcsel(vd, vn, vm, cond, is_d=0):
    return 0x1E200C00 | (_fp_ftype(is_d) << 22) | (vm << 16) | (cond << 12) | (vn << 5) | vd


def fcvt_s_to_d(vd, vn):
    return 0x1E22C000 | (vn << 5) | vd


def fcvt_d_to_s(vd, vn):
    return 0x1E624000 | (vn << 5) | vd


def fcvt_s_to_h(vd, vn):
    return 0x1E23C000 | (vn << 5) | vd


def fcvt_h_to_s(vd, vn):
    return 0x1EE24000 | (vn << 5) | vd


def fcvtns_gp(rd, vn, sf=1, is_d=0):
    return (sf << 31) | 0x1E200000 | (_fp_ftype(is_d) << 22) | (vn << 5) | rd


def fcvtzs_gp(rd, vn, sf=1, is_d=0):
    return (sf << 31) | 0x1E380000 | (_fp_ftype(is_d) << 22) | (vn << 5) | rd


def scvtf_gp(vd, rn, sf=1, is_d=0):
    return (sf << 31) | 0x1E220000 | (_fp_ftype(is_d) << 22) | (rn << 5) | vd


# ---- NEON / AdvSIMD --------------------------------------------------

def movi_zero_q(vd):
    return 0x4F00E400 | vd  # MOVI Vd.16B, #0


def movi_b_q(vd, imm8):
    a = (imm8 >> 7) & 1
    b_ = (imm8 >> 6) & 1
    c = (imm8 >> 5) & 1
    defgh = imm8 & 0x1F
    return 0x4F00E400 | (a << 18) | (b_ << 17) | (c << 16) | (defgh << 5) | vd


def movi_s_q(vd, imm8, shift=0):
    # MOVI Vd.4S, #imm8, LSL #shift
    return 0x4F000400 | ((imm8 >> 5) << 16) | ((shift >> 3) << 13) | ((imm8 & 31) << 5) | vd


def fmov_imm_v(vd, imm8):
    # FMOV Vd.4S, #float with the 8 bits a b c d e f g h
    return 0x4F00F400 | ((imm8 >> 5) << 16) | ((imm8 & 31) << 5) | vd


def movi_d_q(vd, imm8):
    # MOVI Vd.2D, #imm (each byte replicated to 0x00 or 0xFF)
    a = (imm8 >> 7) & 1
    b_ = (imm8 >> 6) & 1
    c = (imm8 >> 5) & 1
    defgh = imm8 & 0x1F
    return 0x6F00E400 | (a << 18) | (b_ << 17) | (c << 16) | (defgh << 5) | vd


def and_v(vd, vn, vm, q=1):
    return (q << 30) | 0x0E201C00 | (vm << 16) | (vn << 5) | vd


def bic_v(vd, vn, vm, q=1):
    return (q << 30) | 0x0E601C00 | (vm << 16) | (vn << 5) | vd


def orr_v(vd, vn, vm, q=1):
    return (q << 30) | 0x0EA01C00 | (vm << 16) | (vn << 5) | vd


def orn_v(vd, vn, vm, q=1):
    return (q << 30) | 0x0EE01C00 | (vm << 16) | (vn << 5) | vd


def eor_v(vd, vn, vm, q=1):
    return (q << 30) | 0x2E201C00 | (vm << 16) | (vn << 5) | vd


def bsl_v(vd, vn, vm, q=1):
    return (q << 30) | 0x2E601C00 | (vm << 16) | (vn << 5) | vd


def bit_v(vd, vn, vm, q=1):
    return (q << 30) | 0x2EA01C00 | (vm << 16) | (vn << 5) | vd


def bif_v(vd, vn, vm, q=1):
    return (q << 30) | 0x2EE01C00 | (vm << 16) | (vn << 5) | vd


def mov_v(vd, vn, q=1):
    return orr_v(vd, vn, vn, q)


def not_v(vd, vn, q=1):
    return (q << 30) | 0x2E205800 | (vn << 5) | vd


# Element size: 0=B(8), 1=H(16), 2=S(32), 3=D(64)
def add_v(vd, vn, vm, sz, q=1):
    return (q << 30) | 0x0E208400 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def sub_v(vd, vn, vm, sz, q=1):
    return (q << 30) | 0x2E208400 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def addp_v(vd, vn, vm, sz, q=1):
    return (q << 30) | 0x0E20BC00 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def abs_v(vd, vn, sz, q=1):
    return (q << 30) | 0x0E20B800 | (sz << 22) | (vn << 5) | vd


def neg_v(vd, vn, sz, q=1):
    return (q << 30) | 0x2E20B800 | (sz << 22) | (vn << 5) | vd


def uqsub_v(vd, vn, vm, sz, q=1):
    return (q << 30) | 0x2E202C00 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def sqadd_v(vd, vn, vm, sz, q=1):
    return (q << 30) | 0x0E200C00 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def sqsub_v(vd, vn, vm, sz, q=1):
    return (q << 30) | 0x0E202C00 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def uqadd_v(vd, vn, vm, sz, q=1):
    return (q << 30) | 0x2E200C00 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def uabd_v(vd, vn, vm, sz, q=1):
    return (q << 30) | 0x2E207400 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def uaddlp_v(vd, vn, sz, q=1):
    return (q << 30) | 0x2E202800 | (sz << 22) | (vn << 5) | vd


def saddlp_v(vd, vn, sz, q=1):
    return (q << 30) | 0x0E202800 | (sz << 22) | (vn << 5) | vd


def uadalp_v(vd, vn, sz, q=1):
    return (q << 30) | 0x2E206800 | (sz << 22) | (vn << 5) | vd


def urhadd_v(vd, vn, vm, sz, q=1):
    return (q << 30) | 0x2E201400 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def umax_v(vd, vn, vm, sz, q=1):
    return (q << 30) | 0x2E206400 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def cmeq_v(vd, vn, vm, sz, q=1):
    return (q << 30) | 0x2E208C00 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def cmeq_zero_v(vd, vn, sz, q=1):
    return (q << 30) | 0x0E209800 | (sz << 22) | (vn << 5) | vd


def cmgt_v(vd, vn, vm, sz, q=1):
    return (q << 30) | 0x0E203400 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def cmgt_zero_v(vd, vn, sz, q=1):
    return (q << 30) | 0x0E208800 | (sz << 22) | (vn << 5) | vd


def cmlt_zero_v(vd, vn, sz, q=1):
    return (q << 30) | 0x0E20A800 | (sz << 22) | (vn << 5) | vd


def mul_v(vd, vn, vm, sz, q=1):
    return (q << 30) | 0x0E209C00 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def smull_v(vd, vn, vm, sz, q=0):
    return (q << 30) | 0x0E20C000 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def umull_v(vd, vn, vm, sz, q=0):
    return (q << 30) | 0x2E20C000 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def smlal_v(vd, vn, vm, sz, q=0):
    return (q << 30) | 0x0E208000 | (sz << 22) | (vm << 16) | (vn << 5) | vd


def sqxtn_v(vd, vn, sz, q=0):
    # sz: 0=8H->8B, 1=4S->4H, 2=2D->2S; q=1 writes upper half (SQXTN2)
    return (q << 30) | 0x0E214800 | (sz << 22) | (vn << 5) | vd


def sqxtun_v(vd, vn, sz, q=0):
    # the same from signed to unsigned numbers
    return (q << 30) | 0x2E212800 | (sz << 22) | (vn << 5) | vd


def xtn_v(vd, vn, sz, q=0):
    return (q << 30) | 0x0E212800 | (sz << 22) | (vn << 5) | vd


def sshll_v(vd, vn, sz, shift=0, q=0):
    # SSHLL / SSHLL2: immh = (1 << sz) | shift
    immh = (1 << sz) | (shift >> 3 if False else 0)
    base_immh_immb = ((1 << sz) << 3) | shift
    return (q << 30) | 0x0F00A400 | (base_immh_immb << 16) | (vn << 5) | vd


def ushll_v(vd, vn, sz, shift=0, q=0):
    base_immh_immb = ((1 << sz) << 3) | shift
    return (q << 30) | 0x2F00A400 | (base_immh_immb << 16) | (vn << 5) | vd


def shl_imm_v(vd, vn, sz, shift, q=1):
    # immh:immb = (8<<sz) + shift
    imm = (8 << sz) + shift
    return (q << 30) | 0x0F005400 | (imm << 16) | (vn << 5) | vd


def ushr_imm_v(vd, vn, sz, shift, q=1):
    # immh:immb = (16<<sz) - shift
    imm = (16 << sz) - shift
    return (q << 30) | 0x2F000400 | (imm << 16) | (vn << 5) | vd


def sshr_imm_v(vd, vn, sz, shift, q=1):
    imm = (16 << sz) - shift
    return (q << 30) | 0x0F000400 | (imm << 16) | (vn << 5) | vd


def _perm(op, vd, vn, vm, sz, q=1):
    return (q << 30) | 0x0E000800 | (sz << 22) | (vm << 16) | (op << 12) | (vn << 5) | vd


def uzp1_v(vd, vn, vm, sz, q=1):
    return _perm(1, vd, vn, vm, sz, q)


def trn1_v(vd, vn, vm, sz, q=1):
    return _perm(2, vd, vn, vm, sz, q)


def zip1_v(vd, vn, vm, sz, q=1):
    return _perm(3, vd, vn, vm, sz, q)


def uzp2_v(vd, vn, vm, sz, q=1):
    return _perm(5, vd, vn, vm, sz, q)


def trn2_v(vd, vn, vm, sz, q=1):
    return _perm(6, vd, vn, vm, sz, q)


def zip2_v(vd, vn, vm, sz, q=1):
    return _perm(7, vd, vn, vm, sz, q)


def ext_v(vd, vn, vm, imm4, q=1):
    return (q << 30) | 0x2E000000 | (vm << 16) | (_ubits(imm4, 4) << 11) | (vn << 5) | vd


def tbl1_v(vd, vn, vm, q=1):
    return (q << 30) | 0x0E000000 | (vm << 16) | (vn << 5) | vd


def dup_gp_v(vd, rn, sz, q=1):
    imm5 = (1 << sz)
    return (q << 30) | 0x0E000C00 | (imm5 << 16) | (rn << 5) | vd


def dup_lane_v(vd, vn, sz, idx, q=1):
    imm5 = (idx << (sz + 1)) | (1 << sz)
    return (q << 30) | 0x0E000400 | (imm5 << 16) | (vn << 5) | vd


def ins_gp_v(vd, idx, rn, sz):
    imm5 = (idx << (sz + 1)) | (1 << sz)
    return 0x4E001C00 | (imm5 << 16) | (rn << 5) | vd


def ins_lane_v(vd, dst_idx, vn, src_idx, sz):
    imm5 = (dst_idx << (sz + 1)) | (1 << sz)
    imm4 = src_idx << sz
    return 0x6E000400 | (imm5 << 16) | (imm4 << 11) | (vn << 5) | vd


def umov(rd, vn, sz, idx):
    q = 1 if sz == 3 else 0
    imm5 = (idx << (sz + 1)) | (1 << sz)
    return (q << 30) | 0x0E003C00 | (imm5 << 16) | (vn << 5) | rd


def fadd_v(vd, vn, vm, is_d=0, q=1):
    return (q << 30) | 0x0E20D400 | (is_d << 22) | (vm << 16) | (vn << 5) | vd


def fsub_v(vd, vn, vm, is_d=0, q=1):
    return (q << 30) | 0x0EA0D400 | (is_d << 22) | (vm << 16) | (vn << 5) | vd


def fmul_v(vd, vn, vm, is_d=0, q=1):
    return (q << 30) | 0x2E20DC00 | (is_d << 22) | (vm << 16) | (vn << 5) | vd


def fdiv_v(vd, vn, vm, is_d=0, q=1):
    return (q << 30) | 0x2E20FC00 | (is_d << 22) | (vm << 16) | (vn << 5) | vd


def faddp_v(vd, vn, vm, is_d=0, q=1):
    return (q << 30) | 0x2E20D400 | (is_d << 22) | (vm << 16) | (vn << 5) | vd


def fmax_v(vd, vn, vm, is_d=0, q=1):
    return (q << 30) | 0x0E20F400 | (is_d << 22) | (vm << 16) | (vn << 5) | vd


def fmin_v(vd, vn, vm, is_d=0, q=1):
    return (q << 30) | 0x0EA0F400 | (is_d << 22) | (vm << 16) | (vn << 5) | vd


def fcmgt_v(vd, vn, vm, is_d=0, q=1):
    return (q << 30) | 0x2EA0E400 | (is_d << 22) | (vm << 16) | (vn << 5) | vd


def fmla_v(vd, vn, vm, is_d=0, q=1):
    return (q << 30) | 0x0E20CC00 | (is_d << 22) | (vm << 16) | (vn << 5) | vd


def fmls_v(vd, vn, vm, is_d=0, q=1):
    return (q << 30) | 0x0EA0CC00 | (is_d << 22) | (vm << 16) | (vn << 5) | vd


def fneg_v(vd, vn, is_d=0, q=1):
    return (q << 30) | 0x2EA0F800 | (is_d << 22) | (vn << 5) | vd


def fabs_v(vd, vn, is_d=0, q=1):
    return (q << 30) | 0x0EA0F800 | (is_d << 22) | (vn << 5) | vd


def fsqrt_v(vd, vn, is_d=0, q=1):
    return (q << 30) | 0x2EA1F800 | (is_d << 22) | (vn << 5) | vd


def fcmge_v(vd, vn, vm, is_d=0, q=1):
    return (q << 30) | 0x2E20E400 | (is_d << 22) | (vm << 16) | (vn << 5) | vd


def fcmeq_v(vd, vn, vm, is_d=0, q=1):
    return (q << 30) | 0x0E20E400 | (is_d << 22) | (vm << 16) | (vn << 5) | vd


def fcvtzs_v(vd, vn, is_d=0, q=1):
    return (q << 30) | 0x0EA1B800 | (is_d << 22) | (vn << 5) | vd


def fcmgt_zero_v(vd, vn, is_d=0, q=1):
    return (q << 30) | 0x0EA0C800 | (is_d << 22) | (vn << 5) | vd


def fcmlt_zero_v(vd, vn, is_d=0, q=1):
    return (q << 30) | 0x0EA0E800 | (is_d << 22) | (vn << 5) | vd


def fcmeq_zero_v(vd, vn, is_d=0, q=1):
    return (q << 30) | 0x0EA0D800 | (is_d << 22) | (vn << 5) | vd


def fmaxnm_v(vd, vn, vm, is_d=0, q=1):
    return (q << 30) | 0x0E20C400 | (is_d << 22) | (vm << 16) | (vn << 5) | vd


def fminnm_v(vd, vn, vm, is_d=0, q=1):
    return (q << 30) | 0x0EA0C400 | (is_d << 22) | (vm << 16) | (vn << 5) | vd


def fcvtns_v(vd, vn, is_d=0, q=1):
    return (q << 30) | 0x0E21A800 | (is_d << 22) | (vn << 5) | vd


def scvtf_v(vd, vn, is_d=0, q=1):
    return (q << 30) | 0x0E21D800 | (is_d << 22) | (vn << 5) | vd


def fcvtl_v(vd, vn, q=0):
    # 4H -> 4S (sz=0)
    return (q << 30) | 0x0E217800 | (vn << 5) | vd


def fcvtn_v(vd, vn, q=0):
    # 4S -> 4H (sz=0)
    return (q << 30) | 0x0E216800 | (vn << 5) | vd


def ucvtf_v(vd, vn, is_d=0, q=1):
    return (q << 30) | 0x2E21D800 | (is_d << 22) | (vn << 5) | vd


def rev64_v(vd, vn, sz, q=1):
    return (q << 30) | 0x0E200800 | (sz << 22) | (vn << 5) | vd


def rev32_v(vd, vn, sz, q=1):
    return (q << 30) | 0x2E200800 | (sz << 22) | (vn << 5) | vd


def rev16_v(vd, vn, q=1):
    return (q << 30) | 0x0E201800 | (vn << 5) | vd
