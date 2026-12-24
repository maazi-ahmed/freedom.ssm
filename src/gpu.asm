; ======================================================================
; gpu.asm - graphics processors, through Vulkan: which ones there are, and
;           a multiplication that shows whether they count correctly
; ======================================================================

GPU_MOST        equ 16
GPU_N           equ 1024                ; rows and columns of the matrix for the check

%ifdef LINUX
%elifdef MACOS
%else
%define VULKAN
%endif
%ifdef VULKAN
%include "spirv.inc"
struc VKC                               ; what belongs to the device being tried
  .device       resq 1
  .queue        resq 1
  .buffers      resq 3
  .memory       resq 3
  .mapped       resq 3
  .module       resq 1
  .set_layout   resq 1
  .layout       resq 1
  .pipeline     resq 1
  .pool         resq 1
  .set          resq 1
  .cmd_pool     resq 1
  .cmd          resq 1
endstruc

section .bss
        alignb  8
imp_vkCreateInstance                    resq 1
imp_vkDestroyInstance                   resq 1
imp_vkEnumeratePhysicalDevices          resq 1
imp_vkGetPhysicalDeviceProperties       resq 1
imp_vkGetPhysicalDeviceMemoryProperties resq 1
imp_vkGetPhysicalDeviceQueueFamilyProperties resq 1
imp_vkCreateDevice                      resq 1
imp_vkDestroyDevice                     resq 1
imp_vkGetDeviceQueue                    resq 1
imp_vkCreateBuffer                      resq 1
imp_vkGetBufferMemoryRequirements       resq 1
imp_vkAllocateMemory                    resq 1
imp_vkBindBufferMemory                  resq 1
imp_vkMapMemory                         resq 1
imp_vkCreateShaderModule                resq 1
imp_vkCreateDescriptorSetLayout         resq 1
imp_vkCreatePipelineLayout              resq 1
imp_vkCreateComputePipelines            resq 1
imp_vkCreateDescriptorPool              resq 1
imp_vkAllocateDescriptorSets            resq 1
imp_vkUpdateDescriptorSets              resq 1
imp_vkCreateCommandPool                 resq 1
imp_vkAllocateCommandBuffers            resq 1
imp_vkBeginCommandBuffer                resq 1
imp_vkCmdBindPipeline                   resq 1
imp_vkCmdBindDescriptorSets             resq 1
imp_vkCmdPushConstants                  resq 1
imp_vkCmdDispatch                       resq 1
imp_vkEndCommandBuffer                  resq 1
imp_vkQueueSubmit                       resq 1
imp_vkQueueWaitIdle                     resq 1
imp_vkDestroyBuffer                     resq 1
imp_vkFreeMemory                        resq 1
imp_vkDestroyShaderModule               resq 1
imp_vkDestroyDescriptorSetLayout        resq 1
imp_vkDestroyPipelineLayout             resq 1
imp_vkDestroyPipeline                   resq 1
imp_vkDestroyDescriptorPool             resq 1
imp_vkDestroyCommandPool                resq 1
vk_instance     resq 1
vk_devices      resq GPU_MOST
vk              resb VKC_size
vk_info         resb 1024               ; a structure for the next call
vk_props        resb 1024
vk_mem          resb 1024
vk_queues       resb 24*16
vk_count        resd 1
vk_family       resd 1
vk_word         resd 4
vk_step         resd 1                  ; where a check ended

section .rdata
w_vulkan:       dw 'v','u','l','k','a','n','-','1','.','d','l','l',0
        align   4, db 0
vk_one:         dd 1.0
vk_names:
        db      "vkCreateInstance", 0
        db      "vkDestroyInstance", 0
        db      "vkEnumeratePhysicalDevices", 0
        db      "vkGetPhysicalDeviceProperties", 0
        db      "vkGetPhysicalDeviceMemoryProperties", 0
        db      "vkGetPhysicalDeviceQueueFamilyProperties", 0
        db      "vkCreateDevice", 0
        db      "vkDestroyDevice", 0
        db      "vkGetDeviceQueue", 0
        db      "vkCreateBuffer", 0
        db      "vkGetBufferMemoryRequirements", 0
        db      "vkAllocateMemory", 0
        db      "vkBindBufferMemory", 0
        db      "vkMapMemory", 0
        db      "vkCreateShaderModule", 0
        db      "vkCreateDescriptorSetLayout", 0
        db      "vkCreatePipelineLayout", 0
        db      "vkCreateComputePipelines", 0
        db      "vkCreateDescriptorPool", 0
        db      "vkAllocateDescriptorSets", 0
        db      "vkUpdateDescriptorSets", 0
        db      "vkCreateCommandPool", 0
        db      "vkAllocateCommandBuffers", 0
        db      "vkBeginCommandBuffer", 0
        db      "vkCmdBindPipeline", 0
        db      "vkCmdBindDescriptorSets", 0
        db      "vkCmdPushConstants", 0
        db      "vkCmdDispatch", 0
        db      "vkEndCommandBuffer", 0
        db      "vkQueueSubmit", 0
        db      "vkQueueWaitIdle", 0
        db      "vkDestroyBuffer", 0
        db      "vkFreeMemory", 0
        db      "vkDestroyShaderModule", 0
        db      "vkDestroyDescriptorSetLayout", 0
        db      "vkDestroyPipelineLayout", 0
        db      "vkDestroyPipeline", 0
        db      "vkDestroyDescriptorPool", 0
        db      "vkDestroyCommandPool", 0
        db      0
        align   4, db 0
; result[row] = sum of matrix[row * n + i] * vector[i]
spv_dot:
        dd      0x07230203, 0x00010000, 0, 46, 0
        SPV     SP_CAPABILITY, 1
        SPV     SP_MEMORY, 0, 1
        SPV     SP_ENTRY, 5, 23, 'main', 0, 7
        SPV     SP_MODE, 23, 17, 64, 1, 1
        SPV     SP_DECORATE, 7, 11, 28
        SPV     SP_DECORATE, 8, 6, 4
        SPV     SP_DECORATE, 9, 3
        SPV     SP_MDECORATE, 9, 0, 35, 0
        SPV     SP_DECORATE, 15, 2
        SPV     SP_MDECORATE, 15, 0, 35, 0
%assign i 0
%rep 3
        SPV     SP_DECORATE, 11+i, 34, 0
        SPV     SP_DECORATE, 11+i, 33, i
  %assign i i+1
%endrep
        SPV     SP_VOID, 1
        SPV     SP_FTYPE, 2, 1
        SPV     SP_FLOAT, 3, 32
        SPV     SP_INT, 4, 32, 0
        SPV     SP_VECTOR, 5, 4, 3
        SPV     SP_POINTER, 6, 1, 5
        SPV     SP_ARRAY, 8, 3
        SPV     SP_STRUCT, 9, 8
        SPV     SP_POINTER, 10, 2, 9
        SPV     SP_POINTER, 14, 2, 3
        SPV     SP_STRUCT, 15, 4
        SPV     SP_POINTER, 16, 9, 15
        SPV     SP_POINTER, 18, 9, 4
        SPV     SP_BOOL, 22
        SPV     SP_CONST, 4, 19, 0
        SPV     SP_CONST, 4, 20, 1
        SPV     SP_CONST, 3, 21, 0
        SPV     SP_VARIABLE, 6, 7, 1
        SPV     SP_VARIABLE, 10, 11, 2
        SPV     SP_VARIABLE, 10, 12, 2
        SPV     SP_VARIABLE, 10, 13, 2
        SPV     SP_VARIABLE, 16, 17, 9
        SPV     SP_FUNCTION, 1, 23, 0, 2
        SPV     SP_LABEL, 24
        SPV     SP_LOAD, 5, 25, 7
        SPV     SP_EXTRACT, 4, 26, 25, 0
        SPV     SP_ACCESS, 18, 27, 17, 19
        SPV     SP_LOAD, 4, 28, 27
        SPV     SP_IMUL, 4, 29, 26, 28
        SPV     SP_BRANCH, 30
        SPV     SP_LABEL, 30
        SPV     SP_PHI, 4, 31, 19, 24, 43, 42
        SPV     SP_PHI, 3, 32, 21, 24, 41, 42
        SPV     SP_BELOW, 22, 33, 31, 28
        SPV     SP_LOOP, 44, 42, 0
        SPV     SP_BRANCH_IF, 33, 34, 44
        SPV     SP_LABEL, 34
        SPV     SP_IADD, 4, 35, 29, 31
        SPV     SP_ACCESS, 14, 36, 11, 19, 35
        SPV     SP_LOAD, 3, 37, 36
        SPV     SP_ACCESS, 14, 38, 12, 19, 31
        SPV     SP_LOAD, 3, 39, 38
        SPV     SP_FMUL, 3, 40, 37, 39
        SPV     SP_FADD, 3, 41, 32, 40
        SPV     SP_BRANCH, 42
        SPV     SP_LABEL, 42
        SPV     SP_IADD, 4, 43, 31, 20
        SPV     SP_BRANCH, 30
        SPV     SP_LABEL, 44
        SPV     SP_ACCESS, 14, 45, 13, 19, 26
        SPV     SP_STORE, 45, 32
        SPV     SP_RETURN
        SPV     SP_END
spv_dot_end:

section CODE

vk_new:                                 ; eax = kind of structure -> rdx = vk_info, empty but for the kind
        push    rdi
        push    rcx
        push    rax
        lea     rdi, [vk_info]
        mov     ecx, 1024/8
        xor     eax, eax
        rep     stosq
        pop     rax
        pop     rcx
        pop     rdi
        lea     rdx, [vk_info]
        mov     [rdx], eax
        ret

; -> eax = how many devices, 0: none, or no Vulkan
gpu_open:
        SAVE    rbx, r12, r13
        lea     rcx, [w_vulkan]
        WCALL   LoadLibraryW
        test    rax, rax
        jz      .none
        mov     rbx, rax
        lea     r12, [vk_names]
        lea     r13, [imp_vkCreateInstance]
.name:
        mov     rcx, rbx
        mov     rdx, r12
        WCALL   GetProcAddress
        test    rax, rax
        jz      .none
        mov     [r13], rax
        add     r13, 8
.end:
        inc     r12
        cmp     byte [r12-1], 0
        jne     .end
        cmp     byte [r12], 0
        jne     .name
        mov     eax, 1                  ; the instance
        call    vk_new
        mov     dword [rdx+72+44], 1 << 22      ; version 1.0
        lea     rax, [rdx+72]
        mov     [rdx+24], rax
        mov     rcx, rdx
        xor     edx, edx
        lea     r8, [vk_instance]
        WCALL   vkCreateInstance
        test    eax, eax
        jnz     .none
        mov     dword [vk_count], GPU_MOST
        mov     rcx, [vk_instance]
        lea     rdx, [vk_count]
        lea     r8, [vk_devices]
        WCALL   vkEnumeratePhysicalDevices
        test    eax, eax
        js      .none
        mov     eax, [vk_count]
        jmp     .ret
.none:
        xor     eax, eax
.ret:
        RESTORE rbx, r12, r13
        ret

command_devices:
        call    gpu_open
        test    eax, eax
        jnz     .some
        PRINT   "no graphics processor with Vulkan was found", 10
        jmp     .ret
.some:
        xor     ebx, ebx
.device:
        lea     rax, [vk_devices]
        mov     r12, [rax+rbx*8]
        mov     rcx, r12
        lea     rdx, [vk_props]
        WCALL   vkGetPhysicalDeviceProperties
        mov     rcx, r12
        lea     rdx, [vk_mem]
        WCALL   vkGetPhysicalDeviceMemoryProperties
        mov     edi, ebx
        call    out_dec
        PRINT   ": "
        lea     rdi, [vk_props+20]
        call    out_z
        cmp     dword [vk_props+16], 1
        jne     .memory
        PRINT   ", shares the memory of the computer"
.memory:
        PRINT   ", "
        xor     r13d, r13d              ; the largest of its own memories
        lea     rdx, [vk_mem+264]
        mov     ecx, [vk_mem+260]
.heap:
        test    dword [rdx+8], 1
        jz      .next_heap
        cmp     r13, [rdx]
        cmovb   r13, [rdx]
.next_heap:
        add     rdx, 16
        dec     ecx
        jnz     .heap
        mov     rdi, r13
        shr     rdi, 20
        call    out_dec
        PRINT   " MiB: "
        call    out_flush
        mov     rdi, r12
        call    gpu_check
        test    eax, eax
        jnz     .works
        PRINT   "does not count correctly (step "
        mov     edi, [vk_step]
        call    out_dec
        PRINT   ")", 10
        jmp     .next
.works:
        PRINT   "counts correctly", 10
.next:
        inc     ebx
        cmp     ebx, [vk_count]
        jb      .device
        call    out_flush
        mov     rcx, [vk_instance]
        xor     edx, edx
        WCALL   vkDestroyInstance
.ret:
        call    out_flush
        xor     edi, edi
        jmp     plat_exit

%macro VKTRY 0                          ; the result of the last call must be 0
        inc     dword [vk_step]
        test    eax, eax
        jnz     .failed
%endmacro

gpu_check:                              ; rdi = device -> eax = 1: a matrix times a vector gave what we get here
        SAVE    rbx, rbp, r12, r13, r14, r15
        mov     r12, rdi
        lea     rbx, [vk]
        mov     rdi, rbx
        mov     ecx, VKC_size/8
        xor     eax, eax
        rep     stosq
        mov     dword [vk_step], 0
        ; a queue that calculates
        mov     dword [vk_word], 16
        mov     rcx, r12
        lea     rdx, [vk_word]
        lea     r8, [vk_queues]
        WCALL   vkGetPhysicalDeviceQueueFamilyProperties
        xor     ecx, ecx
        lea     rdx, [vk_queues]
.family:
        cmp     ecx, [vk_word]
        jae     .failed
        test    dword [rdx], 2
        jnz     .queue
        add     rdx, 24
        inc     ecx
        jmp     .family
.queue:
        mov     [vk_family], ecx
        mov     eax, 3
        call    vk_new
        mov     dword [rdx+20], 1
        lea     rax, [rdx+72]
        mov     [rdx+24], rax
        mov     dword [rax], 2
        mov     ecx, [vk_family]
        mov     [rax+20], ecx
        mov     dword [rax+24], 1
        lea     rcx, [vk_one]
        mov     [rax+32], rcx
        mov     rcx, r12
        xor     r8d, r8d
        lea     r9, [rbx+VKC.device]
        WCALL   vkCreateDevice
        VKTRY
        mov     r14, [rbx+VKC.device]
        mov     rcx, r14
        mov     edx, [vk_family]
        xor     r8d, r8d
        lea     r9, [rbx+VKC.queue]
        WCALL   vkGetDeviceQueue
        ; three buffers that both processors see
        xor     r13d, r13d
.buffer:
        mov     eax, 12
        call    vk_new
        mov     eax, GPU_N*4
        test    r13d, r13d
        jnz     .size
        mov     eax, GPU_N*GPU_N*4
.size:
        mov     [rdx+24], rax
        mov     dword [rdx+32], 0x20
        mov     rcx, r14
        xor     r8d, r8d
        lea     r9, [rbx+VKC.buffers+r13*8]
        WCALL   vkCreateBuffer
        VKTRY
        mov     rcx, r14
        mov     rdx, [rbx+VKC.buffers+r13*8]
        lea     r8, [vk_queues]
        WCALL   vkGetBufferMemoryRequirements
        xor     ecx, ecx
        lea     rsi, [vk_mem+4]
.type:
        cmp     ecx, [vk_mem]
        jae     .failed
        bt      dword [vk_queues+16], ecx
        jnc     .next_type
        mov     eax, [rsi+rcx*8]
        and     eax, 6                  ; to be seen here, without flushing
        cmp     eax, 6
        je      .allocate
.next_type:
        inc     ecx
        jmp     .type
.allocate:
        mov     eax, 5
        call    vk_new
        mov     rax, [vk_queues]
        mov     [rdx+16], rax
        mov     [rdx+24], ecx
        mov     rcx, r14
        xor     r8d, r8d
        lea     r9, [rbx+VKC.memory+r13*8]
        WCALL   vkAllocateMemory
        VKTRY
        mov     rcx, r14
        mov     rdx, [rbx+VKC.buffers+r13*8]
        mov     r8, [rbx+VKC.memory+r13*8]
        xor     r9d, r9d
        WCALL   vkBindBufferMemory
        VKTRY
        mov     rcx, r14
        mov     rdx, [rbx+VKC.memory+r13*8]
        xor     r8d, r8d
        mov     r9, -1
        lea     r10, [rbx+VKC.mapped+r13*8]
        WCALL   vkMapMemory, 0, r10
        VKTRY
        inc     r13d
        cmp     r13d, 3
        jb      .buffer
        ; numbers between -1 and 1
        mov     rdi, [rbx+VKC.mapped]
        mov     ecx, GPU_N*GPU_N
        mov     eax, 12345
        call    .random
        mov     rdi, [rbx+VKC.mapped+8]
        mov     ecx, GPU_N
        call    .random
        ; the program
        mov     eax, 16
        call    vk_new
        mov     qword [rdx+24], spv_dot_end - spv_dot
        lea     rax, [spv_dot]
        mov     [rdx+32], rax
        mov     rcx, r14
        xor     r8d, r8d
        lea     r9, [rbx+VKC.module]
        WCALL   vkCreateShaderModule
        VKTRY
        mov     eax, 32
        call    vk_new
        mov     dword [rdx+20], 3
        lea     rax, [rdx+32]
        mov     [rdx+24], rax
        xor     ecx, ecx
.binding:
        mov     [rax], ecx
        mov     dword [rax+4], 7
        mov     dword [rax+8], 1
        mov     dword [rax+12], 0x20
        add     rax, 24
        inc     ecx
        cmp     ecx, 3
        jb      .binding
        mov     rcx, r14
        xor     r8d, r8d
        lea     r9, [rbx+VKC.set_layout]
        WCALL   vkCreateDescriptorSetLayout
        VKTRY
        mov     eax, 30
        call    vk_new
        mov     dword [rdx+20], 1
        lea     rax, [rbx+VKC.set_layout]
        mov     [rdx+24], rax
        mov     dword [rdx+32], 1
        lea     rax, [rdx+48]
        mov     [rdx+40], rax
        mov     dword [rax], 0x20
        mov     dword [rax+8], 4
        mov     rcx, r14
        xor     r8d, r8d
        lea     r9, [rbx+VKC.layout]
        WCALL   vkCreatePipelineLayout
        VKTRY
        mov     eax, 29
        call    vk_new
        mov     dword [rdx+24], 18
        mov     dword [rdx+44], 0x20
        mov     rax, [rbx+VKC.module]
        mov     [rdx+48], rax
        lea     rax, [rdx+128]
        mov     dword [rax], 'main'
        mov     [rdx+56], rax
        mov     rax, [rbx+VKC.layout]
        mov     [rdx+72], rax
        mov     r9, rdx
        mov     rcx, r14
        xor     edx, edx
        mov     r8d, 1
        lea     r10, [rbx+VKC.pipeline]
        WCALL   vkCreateComputePipelines, 0, r10
        VKTRY
        mov     eax, 33
        call    vk_new
        mov     dword [rdx+20], 1
        mov     dword [rdx+24], 1
        lea     rax, [rdx+40]
        mov     [rdx+32], rax
        mov     dword [rax], 7
        mov     dword [rax+4], 3
        mov     rcx, r14
        xor     r8d, r8d
        lea     r9, [rbx+VKC.pool]
        WCALL   vkCreateDescriptorPool
        VKTRY
        mov     eax, 34
        call    vk_new
        mov     rax, [rbx+VKC.pool]
        mov     [rdx+16], rax
        mov     dword [rdx+24], 1
        lea     rax, [rbx+VKC.set_layout]
        mov     [rdx+32], rax
        mov     rcx, r14
        lea     r8, [rbx+VKC.set]
        WCALL   vkAllocateDescriptorSets
        VKTRY
        mov     eax, 35
        call    vk_new
        xor     ecx, ecx
        lea     rsi, [rdx+3*64]
.write:
        mov     dword [rdx], 35
        mov     rax, [rbx+VKC.set]
        mov     [rdx+16], rax
        mov     [rdx+24], ecx
        mov     dword [rdx+32], 1
        mov     dword [rdx+36], 7
        mov     [rdx+48], rsi
        mov     rax, [rbx+VKC.buffers+rcx*8]
        mov     [rsi], rax
        mov     qword [rsi+16], -1
        add     rsi, 24
        add     rdx, 64
        inc     ecx
        cmp     ecx, 3
        jb      .write
        mov     rcx, r14
        mov     edx, 3
        lea     r8, [vk_info]
        xor     r9d, r9d
        WCALL   vkUpdateDescriptorSets, 0
        ; run it
        mov     eax, 39
        call    vk_new
        mov     ecx, [vk_family]
        mov     [rdx+20], ecx
        mov     rcx, r14
        xor     r8d, r8d
        lea     r9, [rbx+VKC.cmd_pool]
        WCALL   vkCreateCommandPool
        VKTRY
        mov     eax, 40
        call    vk_new
        mov     rax, [rbx+VKC.cmd_pool]
        mov     [rdx+16], rax
        mov     dword [rdx+28], 1
        mov     rcx, r14
        lea     r8, [rbx+VKC.cmd]
        WCALL   vkAllocateCommandBuffers
        VKTRY
        mov     r15, [rbx+VKC.cmd]
        mov     eax, 42
        call    vk_new
        mov     dword [rdx+16], 1
        mov     rcx, r15
        WCALL   vkBeginCommandBuffer
        VKTRY
        mov     rcx, r15
        mov     edx, 1
        mov     r8, [rbx+VKC.pipeline]
        WCALL   vkCmdBindPipeline
        mov     rcx, r15
        mov     edx, 1
        mov     r8, [rbx+VKC.layout]
        xor     r9d, r9d
        lea     r10, [rbx+VKC.set]
        WCALL   vkCmdBindDescriptorSets, 1, r10, 0, 0
        mov     dword [vk_word], GPU_N
        mov     rcx, r15
        mov     rdx, [rbx+VKC.layout]
        mov     r8d, 0x20
        xor     r9d, r9d
        lea     r10, [vk_word]
        WCALL   vkCmdPushConstants, 4, r10
        mov     rcx, r15
        mov     edx, GPU_N/64
        mov     r8d, 1
        mov     r9d, 1
        WCALL   vkCmdDispatch
        mov     rcx, r15
        WCALL   vkEndCommandBuffer
        VKTRY
        mov     eax, 4
        call    vk_new
        mov     dword [rdx+40], 1
        lea     rax, [rbx+VKC.cmd]
        mov     [rdx+48], rax
        mov     r8, rdx
        mov     rcx, [rbx+VKC.queue]
        mov     edx, 1
        xor     r9d, r9d
        WCALL   vkQueueSubmit
        VKTRY
        mov     rcx, [rbx+VKC.queue]
        WCALL   vkQueueWaitIdle
        VKTRY
        ; the same here
        inc     dword [vk_step]
        mov     rsi, [rbx+VKC.mapped]
        mov     r8, [rbx+VKC.mapped+16]
        mov     r9d, GPU_N
.row:
        mov     rdi, [rbx+VKC.mapped+8]
        xorps   xmm0, xmm0
        mov     ecx, GPU_N
.column:
        movss   xmm1, [rsi]
        mulss   xmm1, [rdi]
        addss   xmm0, xmm1
        add     rsi, 4
        add     rdi, 4
        dec     ecx
        jnz     .column
        subss   xmm0, [r8]
        mulss   xmm0, xmm0
        comiss  xmm0, [f_1e_6]          ; not a number: that is wrong as well
        ja      .failed
        jp      .failed
        add     r8, 4
        dec     r9d
        jnz     .row
        mov     ebp, 1
        jmp     .close
.failed:
        xor     ebp, ebp
.close:
        mov     r14, [rbx+VKC.device]
        test    r14, r14
        jz      .closed
%macro VKDROP 2                         ; what, function (0 is allowed)
        mov     rcx, r14
        mov     rdx, [rbx+VKC.%1]
        xor     r8d, r8d
        WCALL   %2
%endmacro
        VKDROP  cmd_pool, vkDestroyCommandPool
        VKDROP  pool, vkDestroyDescriptorPool
        VKDROP  pipeline, vkDestroyPipeline
        VKDROP  layout, vkDestroyPipelineLayout
        VKDROP  set_layout, vkDestroyDescriptorSetLayout
        VKDROP  module, vkDestroyShaderModule
%assign i 0
%rep 3
        VKDROP  buffers+i*8, vkDestroyBuffer
        VKDROP  memory+i*8, vkFreeMemory
  %assign i i+1
%endrep
        mov     rcx, r14
        xor     edx, edx
        WCALL   vkDestroyDevice
.closed:
        mov     eax, ebp
        RESTORE rbx, rbp, r12, r13, r14, r15
        ret
.random:                                ; rdi = floats, ecx = how many, eax = seed
        imul    eax, eax, 1664525
        add     eax, 1013904223
        cvtsi2ss xmm0, eax
        mulss   xmm0, [f_2p_31]
        movss   [rdi], xmm0
        add     rdi, 4
        dec     ecx
        jnz     .random
        ret

section .rdata
        align   4, db 0
f_2p_31:        dd 4.656612873077393e-10
section CODE
%else
command_devices:
        PRINT   "graphics processors are found on Windows only so far", 10
        call    out_flush
        xor     edi, edi
        jmp     plat_exit
%endif
