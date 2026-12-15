## Check that llvm-dwarfdump decodes NVIDIA's encoding of the inline registers
## of DWARF issue 140906.1 (two-level line tables):
##   - DW_LNE_NVIDIA_inlined_call (0x90), DW_LNS_inlined_call in the proposal:
##     sets the context and function_name registers (ULEB128 each);
##   - DW_LNE_NVIDIA_set_function_name (0x91), DW_LNE_set_function_name in the
##     proposal: sets the function_name register (ULEB128);
##   - a 4-byte .debug_str offset after the file name table, which function
##     names are relative to.
## The context is the number of the row that is the calling context, counted
## from 1 within the sequence. Only an earlier row can be one. Both registers
## are 0 at the start of each sequence and only the inline opcodes change them.

# RUN: llvm-mc -filetype=obj -triple=x86_64-pc-linux %s -o %t.o
# RUN: llvm-dwarfdump --debug-line %t.o 2>&1 \
# RUN:   | FileCheck %s --implicit-check-not=warning: --implicit-check-not=inlined:
# RUN: llvm-dwarfdump --debug-line --verbose %t.o 2>&1 \
# RUN:   | FileCheck %s --check-prefix=VERBOSE --implicit-check-not=warning:

# CHECK:      file_names[  1]:
# CHECK-NEXT:            name: "inl.cu"
# CHECK:      file_names[  2]:
# CHECK-NEXT:            name: "inl.cuh"
# CHECK:      function_name_base: 0x00000007

# CHECK:      0x0000000000001000      7      0      1
# CHECK-NEXT: 0x0000000000001010      8      0      1
# CHECK-NEXT: 0x0000000000001020      5      0      2
# CHECK-NEXT:   inlined: _Z3midPi (context 2, called from file 1 line 8 column 0)
# CHECK-NEXT: 0x0000000000001020      2      0      2
# CHECK-NEXT:   inlined: _Z4leafPi (context 3, called from file 2 line 5 column 0)
# CHECK-NEXT: 0x0000000000001030      3      0      2
# CHECK-NEXT:   inlined: _Z3midPi (context 3, called from file 2 line 5 column 0)
# CHECK-NEXT: 0x0000000000001040      9      0      1
# CHECK-NEXT: 0x0000000000001050     10      0      1
# CHECK-NEXT:   inlined: _Z4leafPi (context 7, not an earlier row)
# CHECK-NEXT: 0x0000000000001060     11      0      1
# CHECK-NEXT:   inlined: _Z4leafPi (context 99, not an earlier row)
# CHECK-NEXT: 0x0000000000001070     11      0      1 {{.*}} end_sequence
# CHECK-NEXT: 0x0000000000002000     20      0      1
# CHECK-NEXT: 0x0000000000002010     21      0      2
# CHECK-NEXT:   inlined: _Z3midPi (context 1, called from file 1 line 20 column 0)
# CHECK-NEXT: 0x0000000000002020     21      0      2
# CHECK-NEXT:   inlined: <no name> (context 1, called from file 1 line 20 column 0)
# CHECK-NEXT: 0x0000000000002030     21      0      2 {{.*}} end_sequence

# VERBOSE:      DW_LNE_NVIDIA_inlined_call (context 2, function_name 0xa)
# VERBOSE:      DW_LNE_NVIDIA_inlined_call (context 3, function_name 0x0)
# VERBOSE:      DW_LNE_NVIDIA_set_function_name (0xa)
# VERBOSE:      DW_LNE_NVIDIA_inlined_call (context 0, function_name 0x0)
# VERBOSE:      DW_LNE_NVIDIA_inlined_call (context 7, function_name 0x0)
# VERBOSE:      DW_LNE_NVIDIA_inlined_call (context 99, function_name 0x0)
# VERBOSE:      DW_LNE_NVIDIA_inlined_call (context 1, function_name 0xa)
# VERBOSE:      DW_LNE_NVIDIA_inlined_call (context 1, function_name 0xfffffffffffffffb)

  .section .debug_str,"MS",@progbits,1
.Lstr_start:
  .asciz "unused"                   # Before the base.
.Lnames:
  .asciz "_Z4leafPi"                # Base + 0x0.
  .asciz "_Z3midPi"                 # Base + 0xa.

  .section .debug_line,"",@progbits
  .long .Lunit_end - .Lunit_start   # unit_length
.Lunit_start:
  .short 2                          # version
  .long .Lheader_end - .Lheader_start # header_length
.Lheader_start:
  .byte 1                           # minimum_instruction_length
  .byte 1                           # default_is_stmt
  .byte -5                          # line_base
  .byte 14                          # line_range
  .byte 10                          # opcode_base
  .byte 0, 1, 1, 1, 1, 0, 0, 0, 1   # standard_opcode_lengths
  .asciz "/tmp"                     # include_directories[1]
  .byte 0
  .asciz "inl.cu"                   # file_names[1]
  .byte 1, 0, 0
  .asciz "inl.cuh"                  # file_names[2]
  .byte 1, 0, 0
  .byte 0
  .long .Lnames - .Lstr_start       # function name base
.Lheader_end:

## First sequence.
  .byte 0, 9, 2                     # DW_LNE_set_address
  .quad 0x1000
  .byte 3, 6                        # DW_LNS_advance_line (7)
  .byte 1                           # DW_LNS_copy: row 1, not inlined
  .byte 2, 0x10                     # DW_LNS_advance_pc
  .byte 3, 1                        # DW_LNS_advance_line (8)
  .byte 1                           # DW_LNS_copy: row 2
  .byte 0, 3, 0x90, 2, 0xa          # inlined_call: context 2, _Z3midPi
  .byte 4, 2                        # DW_LNS_set_file (2)
  .byte 2, 0x10                     # DW_LNS_advance_pc
  .byte 3, 0x7d                     # DW_LNS_advance_line (5)
  .byte 1                           # DW_LNS_copy: row 3, called from row 2
  .byte 0, 3, 0x90, 3, 0            # inlined_call: context 3, _Z4leafPi
  .byte 3, 0x7d                     # DW_LNS_advance_line (2)
  .byte 1                           # DW_LNS_copy: row 4, called from row 3
  .byte 0, 2, 0x91, 0xa             # set_function_name: _Z3midPi
  .byte 2, 0x10                     # DW_LNS_advance_pc
  .byte 3, 1                        # DW_LNS_advance_line (3)
  .byte 1                           # DW_LNS_copy: row 5, same context
  .byte 0, 3, 0x90, 0, 0            # inlined_call: context 0
  .byte 4, 1                        # DW_LNS_set_file (1)
  .byte 2, 0x10                     # DW_LNS_advance_pc
  .byte 3, 6                        # DW_LNS_advance_line (9)
  .byte 1                           # DW_LNS_copy: row 6, not inlined
  .byte 0, 3, 0x90, 7, 0            # inlined_call: context 7 (the row itself)
  .byte 2, 0x10                     # DW_LNS_advance_pc
  .byte 3, 1                        # DW_LNS_advance_line (10)
  .byte 1                           # DW_LNS_copy: row 7
  .byte 0, 3, 0x90, 99, 0           # inlined_call: context 99 (past the rows)
  .byte 2, 0x10                     # DW_LNS_advance_pc
  .byte 3, 1                        # DW_LNS_advance_line (11)
  .byte 1                           # DW_LNS_copy: row 8
  .byte 2, 0x10                     # DW_LNS_advance_pc
  .byte 0, 1, 1                     # DW_LNE_end_sequence: resets the registers

## Second sequence: contexts count from its own first row.
  .byte 0, 9, 2                     # DW_LNE_set_address
  .quad 0x2000
  .byte 3, 19                       # DW_LNS_advance_line (20)
  .byte 1                           # DW_LNS_copy: row 1, not inlined
  .byte 0, 3, 0x90, 1, 0xa          # inlined_call: context 1, _Z3midPi
  .byte 4, 2                        # DW_LNS_set_file (2)
  .byte 2, 0x10                     # DW_LNS_advance_pc
  .byte 3, 1                        # DW_LNS_advance_line (21)
  .byte 1                           # DW_LNS_copy: row 2, called from row 1
  .byte 2, 0x10                     # DW_LNS_advance_pc
  .byte 0, 12, 0x90, 1              # inlined_call: context 1, and a name
  .byte 0xfb, 0xff, 0xff, 0xff, 0xff  #   offset of 2^64 - 5, which the base
  .byte 0xff, 0xff, 0xff, 0xff, 0x01  #   would wrap around to 2
  .byte 1                           # DW_LNS_copy: row 3, with no name
  .byte 2, 0x10                     # DW_LNS_advance_pc
  .byte 0, 1, 1                     # DW_LNE_end_sequence
.Lunit_end:
