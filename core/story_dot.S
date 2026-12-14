// Xtensa LX7 / ESP32-S3 PIE. a2: weights, a3: activation, a4: output,
// a5: rows, a6: cols. Contract and portable implementation in story_dot.h.
// Every matrix load advances by exactly 16 bytes. No overread at either end.
    .text
    .align 4
    .global story_dot
    .type story_dot, @function
story_dot:
    entry sp, 32
    bltz a5, .Ldone
    beqz a5, .Ldone
    beqi a6, 32, .L32
    beqi a6, 64, .L64
    movi a7, 128
    bne a6, a7, .Lgeneric

// Keep activations 0..63 resident in q0..q3 for the whole output group.
// Each fused VMULAS consumes one pair and loads an independent 16-byte
// block. q4..q7 rotate between matrix and activation fragments.
    ee.vld.128.ip q0, a3, 16
    ee.vld.128.ip q1, a3, 16
    ee.vld.128.ip q2, a3, 16
    ee.vld.128.ip q3, a3, 16
    loop a5, .Ldone
    ee.zero.accx
    ee.vld.128.ip q4, a2, 16
    ee.vld.128.ip q5, a2, 16
    ee.vmulas.s8.accx.ld.ip q6, a2, 16, q4, q0
    ee.vmulas.s8.accx.ld.ip q7, a2, 16, q5, q1
    ee.vmulas.s8.accx.ld.ip q4, a2, 16, q6, q2
    ee.vmulas.s8.accx.ld.ip q5, a3, 16, q7, q3
    ee.vld.128.ip q6, a2, 16
    ee.vmulas.s8.accx.ld.ip q7, a3, 16, q4, q5
    ee.vld.128.ip q4, a2, 16
    ee.vmulas.s8.accx.ld.ip q5, a3, 16, q6, q7
    ee.vld.128.ip q6, a2, 16
    ee.vmulas.s8.accx.ld.ip q7, a3, -48, q4, q5
    ee.vmulas.s8.accx q6, q7
    rur.accx_0 a7
    s32i a7, a4, 0
    addi a4, a4, 4
.Ldone:
    retw

// A single attention head. The active key count can be any row count,
// including one when the current token is the first in a new context.
.L32:
    ee.vld.128.ip q0, a3, 16
    ee.vld.128.ip q1, a3, 16
    loop a5, .L32_done
    ee.vld.128.ip q2, a2, 16
    ee.vld.128.ip q3, a2, 16
    ee.zero.accx
    ee.vmulas.s8.accx q2, q0
    ee.vmulas.s8.accx q3, q1
    rur.accx_0 a7
    s32i a7, a4, 0
    addi a4, a4, 4
.L32_done:
    retw

// For 64 columns keep the entire activation in q0..q3, so only the
// matrix is streamed. Each row reads exactly four blocks of weights.
.L64:
    ee.vld.128.ip q0, a3, 16
    ee.vld.128.ip q1, a3, 16
    ee.vld.128.ip q2, a3, 16
    ee.vld.128.ip q3, a3, 16
    loop a5, .L64_done
    ee.zero.accx
    ee.vld.128.ip q4, a2, 16
    ee.vld.128.ip q5, a2, 16
    ee.vmulas.s8.accx.ld.ip q6, a2, 16, q4, q0
    ee.vmulas.s8.accx.ld.ip q7, a2, 16, q5, q1
    ee.vmulas.s8.accx q6, q2
    ee.vmulas.s8.accx q7, q3
    rur.accx_0 a7
    s32i a7, a4, 0
    addi a4, a4, 4
.L64_done:
    retw

// Choose the 32-column tail once per matrix. Aligned widths keep the
// original 64-column loop with no per-row branch.
    .macro wide_rows tail32
    srli a6, a6, 6
    .if \tail32
    nop.n  // Align LOOP once outside the row body.
    .endif
.Lwide_row\@:
    mov a7, a3
    ee.zero.accx
    loop a6, .Lwide_end\@
    ee.vld.128.ip q0, a2, 16
    ee.vld.128.ip q1, a7, 16
    ee.vld.128.ip q2, a2, 16
    ee.vmulas.s8.accx.ld.ip q3, a7, 16, q0, q1
    ee.vld.128.ip q4, a2, 16
    ee.vmulas.s8.accx.ld.ip q5, a7, 16, q2, q3
    ee.vld.128.ip q6, a2, 16
    ee.vmulas.s8.accx.ld.ip q7, a7, 16, q4, q5
    ee.vmulas.s8.accx q6, q7
.Lwide_end\@:
    .if \tail32
    ee.vld.128.ip q0, a2, 16
    ee.vld.128.ip q1, a7, 16
    ee.vld.128.ip q2, a2, 16
    ee.vmulas.s8.accx.ld.ip q3, a7, 16, q0, q1
    ee.vmulas.s8.accx q2, q3
    .endif
    rur.accx_0 a7
    s32i a7, a4, 0
    addi a4, a4, 4
    addi a5, a5, -1
    bnez a5, .Lwide_row\@
    retw
    .endm

.Lgeneric:
    extui a7, a6, 0, 6
    bnez a7, .Lremainder
    wide_rows 0

.Lremainder:
    bnei a7, 32, .Lsingle
    wide_rows 1

.Lsingle:
    srli a6, a6, 4
.Lnarrow_row:
    mov a7, a3
    ee.zero.accx
    loop a6, .Lnarrow_end
    ee.vld.128.ip q0, a2, 16
    ee.vld.128.ip q1, a7, 16
    ee.vmulas.s8.accx q0, q1
.Lnarrow_end:
    rur.accx_0 a7
    s32i a7, a4, 0
    addi a4, a4, 4
    addi a5, a5, -1
    bnez a5, .Lnarrow_row
    retw
    .size story_dot, .-story_dot
