; ======================================================================
; vulkan.asm - graphics processors, through Vulkan: which ones there are,
;              their memory, programs and commands
;
; Everything here works with a GD, the record of a device.  Memory comes in
; pieces (GM) with an address that programs on the device can use.
; ======================================================================

GPU_MOST        equ 16
GPU_PIPES       equ 512
GPU_TICK        equ 424                 ; where it stands in the limits of a device
GPU_GROUP_MEMORY equ 216                ;   and memory of a group
GPU_TILE_ROW    equ 72                  ; floats from one row or column of a tile to the next (64 would hit the same banks)
GPU_LAPS        equ 64 << 20            ; bytes that go over at once

%ifndef MACOS
%define VULKAN
%endif

%ifdef LINUX
%define VK_HINT " (it needs libvulkan.so.1 and a driver)"
%else
%define VK_HINT ""
%endif

struc GM                                ; a piece of memory of a device
  .buffer       resq 1
  .memory       resq 1
  .address      resq 1                  ; for its programs,
  .map          resq 1                  ;   and for us, 0 = we cannot reach it
  .size         resq 1
endstruc

struc GD                                ; a device
  .phys         resq 1
  .device       resq 1
  .queue        resq 1
  .cmd_pool     resq 1
  .layout       resq 1                  ; the same for all programs
  .fence        resq 1
  .cmd          resq 1                  ; for copies
  .lap          resq 1                  ; GM they go through
  .back         resq 1                  ; GM for what comes back
  .heap         resq 1                  ; bytes of its memory
  .taken        resq 1                  ; bytes that we have taken of it
  .largest      resq 1                  ; the largest piece it gives
  .heap_n       resd 1                  ; which one that is
  .family       resd 1
  .local        resd 1                  ; type of its own memory,
  .shared       resd 1                  ;   of memory that both write,
  .cached       resd 1                  ;   and of what we read
  .direct       resd 1                  ; 1 = all of its own memory can be written by us
  .kind         resd 1                  ; 1 = shares the memory of the computer, 2 = has its own, 4 = is no graphics processor
  .vendor       resd 1
  .subgroup     resd 1
  .tick         resd 1                  ; nanoseconds of a tick of its clock (a float)
  .usable       resd 1                  ; 0 = something is missing that our programs need
  .count        resd 1                  ; pipelines
  .shareable    resd 1                  ; bytes of memory that a group can have
  .coop         resd 1                  ; matrices that a subgroup multiplies: 0 = none, else J(21)
  .cm           resd 1                  ; their sizes: rows, columns, and how many numbers are summed
  .cn           resd 1
  .ck           resd 1
  .coop_sub     resd 1                  ; the subgroup for them,
  .coop_pin     resd 1                  ;   1 = it has to be asked for
  .uuid         resq 2
  .name         resb 256
  .pipes        resq 2 * GPU_PIPES      ; what each was made from, the pipeline
endstruc

struc GK                                ; what a pipeline is made from
  .program      resq 1
  .part         resq 1
  .j            resd 8
endstruc

section .bss
        alignb  8
%macro VKNAMES 1-*
  %rep %0
imp_vk%1        resq 1
    %rotate 1
  %endrep
%endmacro
%macro VKALL 1                          ; all functions, in one order
        %1      CreateInstance, DestroyInstance, EnumeratePhysicalDevices, GetPhysicalDeviceProperties2
        %1      GetPhysicalDeviceFeatures2, GetPhysicalDeviceMemoryProperties, GetPhysicalDeviceQueueFamilyProperties
        %1      CreateDevice, DestroyDevice, GetDeviceQueue, CreateBuffer, DestroyBuffer, GetBufferMemoryRequirements
        %1      AllocateMemory, FreeMemory, BindBufferMemory, MapMemory, GetBufferDeviceAddress
        %1      CreateShaderModule, DestroyShaderModule, CreatePipelineLayout, CreateComputePipelines, DestroyPipeline
        %1      CreateCommandPool, DestroyCommandPool, AllocateCommandBuffers, BeginCommandBuffer, EndCommandBuffer
        %1      CmdBindPipeline, CmdPushConstants, CmdDispatch, CmdCopyBuffer, CmdPipelineBarrier, CmdFillBuffer
        %1      CreateFence, DestroyFence, ResetFences, WaitForFences, QueueSubmit, DeviceWaitIdle, DestroyPipelineLayout
        %1      GetPhysicalDeviceMemoryProperties2, CreateQueryPool, CmdResetQueryPool, CmdWriteTimestamp, GetQueryPoolResults
%endmacro
        VKALL   VKNAMES
imp_vkCoop      resq 1                  ; vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR
vk_coops        resb 64*56              ; what it says
vk_extend       resq 2                  ; names of extensions
vk_instance     resq 1
vk_phys         resq GPU_MOST
vk_count        resd 1
gpu_n           resd 1                  ; devices we know
gpus            resb GPU_MOST * GD_size
        alignb  8
vk_info         resb 1024               ; a structure for the next call
vk_more         resb 1024               ;   and what hangs on it
vk_mem          resb 1024
vk_queues       resb 24*16
vk_word         resd 4
vk_cmds         resq 2
        alignb  8
gpu_asked       resq 1                  ; bytes of the piece that was asked for last
vk_error        resd 1                  ; the last one
vk_missed       resd 1                  ; 1 = it was said that there is none

section .rdata
%ifdef LINUX
w_vulkan:       db "libvulkan.so.1", 0
%else
w_vulkan:       dw 'v','u','l','k','a','n','-','1','.','d','l','l',0
%endif
        align   4, db 0
vk_one:         dd 1.0
%macro VKSTRINGS 1-*
  %rep %0
        db      "vk", %str(%1), 0
    %rotate 1
  %endrep
%endmacro
vk_names:
        VKALL   VKSTRINGS
        db      0
vk_find:        db "vkGetInstanceProcAddr", 0
vk_coop_name:   db "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR", 0
vk_ext_coop:    db "VK_KHR_cooperative_matrix", 0
vk_ext_size:    db "VK_EXT_subgroup_size_control", 0
section CODE

%ifdef VULKAN
; VK function, arguments (registers of 64 bits, numbers, qword [..]) -> eax.  Only rbx rbp r12-r15 are kept
%macro VK 1-*
  %assign %%n %0 - 1
  %rep %0 - 1
    %rotate -1
        push    %1
  %endrep
  %rotate -1
        mov     rax, [imp_vk%1]
        mov     r10d, %%n
        call    vk_call
        add     rsp, %%n * 8
%endmacro

%ifdef LINUX
%define vk_call c_call
%else
vk_call:                                ; rax = function, r10d arguments on the stack
        push    rbp
        mov     rbp, rsp
        lea     r11d, [r10*8+32]
        sub     rsp, r11
        and     rsp, -16
        mov     ecx, r10d
        lea     rsi, [rbp+16]
        mov     rdi, rsp
        rep     movsq
        mov     rcx, [rsp]
        mov     rdx, [rsp+8]
        mov     r8, [rsp+16]
        mov     r9, [rsp+24]
        call    rax
        leave
        ret
%endif

; Before anything else: on Linux libraries need the loader of the system, and the program is started once more
; when graphics processors are wanted.  Without --device and --gpu-layers only when there could be one
gpu_prepare:
%ifdef LINUX
        cmp     dword [opt_devices], 0
        jne     plat_again
        mov     rax, [opt_search]
        or      rax, [opt_remove]
        or      rax, [opt_tokenize]
        or      rax, [opt_detokenize]
        or      rax, [opt_grammars]
        or      rax, [opt_choose]
        jnz     .ret
        mov     eax, [opt_list]
        or      eax, [opt_pull]
        or      eax, [opt_info]
        jnz     .ret
        call    gpu_wish
        test    eax, eax
        jz      .ret
        call    gpu_asked_for
        jnz     plat_again
        lea     rsi, [w_vulkan]
        call    plat_may_have
        jnz     plat_again
.ret:
%endif
        ret

gpu_asked_for:                          ; -> ZF clear: the user has asked for a graphics processor
        cmp     qword [opt_dev], 0
        jne     .ret
        mov     rax, [opt_ngl]
        test    rax, rax
        jz      .ret
        cmp     dword [rax], 'auto'
.ret:
        ret

vk_new:                                 ; eax = kind of structure -> rdx = vk_info, empty but for the kind
        SAVE    rdi, rcx, rax
        lea     rdi, [vk_info]
        mov     ecx, 2048/8
        xor     eax, eax
        rep     stosq
        RESTORE rdi, rcx, rax
        lea     rdx, [vk_info]
        mov     [rdx], eax
        ret

; -> eax = how many devices there are in gpus, 0: none, or no Vulkan
gpu_open:
        SAVE    rbx, rbp, r12, r13
        mov     eax, [gpu_n]
        cmp     qword [vk_instance], 0
        jne     .ret
%ifdef LINUX
        cmp     dword [c_ready], 0      ; (the loader of the system was not there)
        je      .none
        cmp     qword [lib_dlopen], 0
        je      .none
        lea     rcx, [w_vulkan]
        LIBC    dlopen, rcx, 2          ; everything at once, only for us
%else
        lea     rcx, [w_vulkan]
        WCALL   LoadLibraryW
%endif
        test    rax, rax
        jz      .none
        mov     rbx, rax
        lea     r12, [vk_names]
        lea     r13, [imp_vkCreateInstance]
.name:
%ifdef LINUX
        LIBC    dlsym, rbx, r12
%else
        mov     rcx, rbx
        mov     rdx, r12
        WCALL   GetProcAddress
%endif
        test    rax, rax                ; (an old one has not all of them)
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
        lea     rax, [rdx+72]
        mov     [rdx+24], rax
        mov     dword [rax+44], (1 << 22) | (2 << 12)   ; version 1.2
        lea     rcx, [vk_instance]
        VK      CreateInstance, rdx, 0, rcx
        test    eax, eax
        jnz     .none
        lea     rdx, [vk_find]          ; functions that only some have
%ifdef LINUX
        LIBC    dlsym, rbx, rdx
%else
        mov     rcx, rbx
        WCALL   GetProcAddress
%endif
        test    rax, rax
        jz      .plain
        mov     [imp_vkCoop], rax
        lea     rdx, [vk_coop_name]
        VK      Coop, qword [vk_instance], rdx
        mov     [imp_vkCoop], rax
.plain:
        mov     dword [vk_count], GPU_MOST
        lea     rcx, [vk_count]
        lea     rdx, [vk_phys]
        VK      EnumeratePhysicalDevices, qword [vk_instance], rcx, rdx
        test    eax, eax
        js      .none
        xor     ebp, ebp
.device:
        cmp     ebp, [vk_count]
        jae     .done
        lea     rax, [vk_phys]
        mov     rdi, [rax+rbp*8]
        call    gpu_look
        inc     ebp
        jmp     .device
.done:
        mov     eax, [gpu_n]
        test    eax, eax
        jnz     .ret
.none:
        cmp     dword [opt_devices], 0  ; (that says it itself)
        jne     .quiet
        call    gpu_asked_for
        jz      .quiet
        cmp     dword [vk_missed], 0
        jne     .quiet
        mov     dword [vk_missed], 1
        call    log_on
        PRINT   "no graphics processor with Vulkan was found", VK_HINT, ": the processor does all the work", 10
        call    log_off
.quiet:
        xor     eax, eax
.ret:
        RESTORE rbx, rbp, r12, r13
        ret

gpu_look:                               ; rdi = what Vulkan calls it: one more GD, unless we have it already
        SAVE    rbx, rbp, r12
        mov     eax, [gpu_n]
        imul    rax, rax, GD_size
        lea     rbx, [gpus]
        add     rbx, rax
        mov     r12, rdi
        mov     [rbx+GD.phys], rdi
        ; names and numbers
        mov     eax, 1000059001
        call    vk_new
        lea     rcx, [vk_more]
        mov     [rdx+8], rcx
        mov     dword [rcx], 1000071004         ; which one it is
        lea     rax, [rcx+128]
        mov     [rcx+8], rax
        mov     dword [rax], 1000094000         ; subgroups
        lea     rcx, [rax+128]
        mov     [rax+8], rcx
        mov     dword [rcx], 1000168000         ; the largest piece of memory
        VK      GetPhysicalDeviceProperties2, r12, rdx
        lea     rdx, [vk_info+16]
        cmp     dword [rdx], (1 << 22) | (2 << 12)
        jb      .ret
        mov     eax, [rdx+8]
        mov     [rbx+GD.vendor], eax
        mov     eax, [rdx+16]
        mov     [rbx+GD.kind], eax
        mov     eax, [rdx+296+GPU_TICK]
        mov     [rbx+GD.tick], eax
        mov     eax, [rdx+296+GPU_GROUP_MEMORY]
        mov     [rbx+GD.shareable], eax
        lea     rsi, [rdx+20]
        lea     rdi, [rbx+GD.name]
        mov     ecx, 255
        rep     movsb
        lea     rdx, [vk_more]
        mov     rax, [rdx+16]
        mov     [rbx+GD.uuid], rax
        mov     rax, [rdx+24]
        mov     [rbx+GD.uuid+8], rax
        mov     eax, [rdx+128+16]
        mov     [rbx+GD.subgroup], eax
        mov     ebp, [rdx+128+24]               ; what subgroups can do
        mov     rax, [rdx+256+24]
        mov     [rbx+GD.largest], rax
        ; the same device through another driver entry?
        lea     rdx, [gpus]
.same:
        cmp     rdx, rbx
        jae     .new
        mov     rax, [rdx+GD.uuid]
        mov     rcx, [rdx+GD.uuid+8]
        add     rdx, GD_size
        cmp     rax, [rbx+GD.uuid]
        jne     .same
        cmp     rcx, [rbx+GD.uuid+8]
        jne     .same
        jmp     .ret
.new:
        ; does it have what we need?
        mov     eax, 1000059000
        call    vk_new
        lea     rcx, [vk_more]
        mov     [rdx+8], rcx
        mov     dword [rcx], 49
        lea     rax, [rcx+128]
        mov     [rcx+8], rax
        mov     dword [rax], 51
        VK      GetPhysicalDeviceFeatures2, r12, rdx
        lea     rdx, [vk_more]
        mov     eax, [rdx+16]                   ; 16 bits in memory,
        and     eax, [rdx+128+168]              ;   addresses,
        and     ebp, 5                          ;   sums in subgroups
        cmp     ebp, 5
        je      .subgroups
        xor     eax, eax
.subgroups:
        mov     [rbx+GD.usable], eax
        ; memory
        lea     rdx, [vk_mem]
        VK      GetPhysicalDeviceMemoryProperties, r12, rdx
        mov     eax, -1
        mov     [rbx+GD.local], eax
        mov     [rbx+GD.shared], eax
        mov     [rbx+GD.cached], eax
        lea     rsi, [vk_mem+4]
        lea     rdi, [vk_mem+264]
        xor     r8d, r8d                        ; the largest heap of its own
        xor     ecx, ecx
.heap:
        cmp     ecx, [vk_mem+260]
        jae     .heaps
        mov     eax, ecx
        shl     eax, 4
        test    dword [rdi+rax+8], 1
        jz      .next_heap
        cmp     r8, [rdi+rax]
        jae     .next_heap
        mov     r8, [rdi+rax]
        mov     [rbx+GD.heap_n], ecx
.next_heap:
        inc     ecx
        jmp     .heap
.heaps:
        mov     [rbx+GD.heap], r8
        xor     ecx, ecx
.type:
        cmp     ecx, [vk_mem]
        jae     .types
        mov     eax, [rsi+rcx*8]                ; 1 its own, 2 seen by us, 4 without flushing, 8 cached
        mov     edx, [rsi+rcx*8+4]
        shl     edx, 4
        mov     r9, [rdi+rdx]                   ; of a heap that large
        test    eax, 0xC0                       ; (memory with special rules)
        jnz     .next_type
        test    eax, 1
        jz      .not_local
        cmp     r9, r8
        jne     .not_local
        mov     edx, eax
        and     edx, 6
        cmp     edx, 6
        je      .direct
        cmp     dword [rbx+GD.local], 0
        jge     .not_local
        mov     [rbx+GD.local], ecx
        jmp     .not_local
.direct:
        cmp     dword [rbx+GD.direct], 0
        jne     .not_local
        mov     [rbx+GD.local], ecx
        cmp     dword [opt_gpu_apart], 0
        jne     .apart
        mov     dword [rbx+GD.direct], 1
.apart:
.not_local:
        mov     edx, eax
        and     edx, 6
        cmp     edx, 6
        jne     .next_type
        test    eax, 1                          ; rather the memory of the computer
        jz      .is_shared
        cmp     dword [rbx+GD.shared], 0
        jge     .maybe_cached
.is_shared:
        test    eax, 8
        jz      .set_shared
        cmp     dword [rbx+GD.shared], 0
        jge     .maybe_cached
.set_shared:
        mov     [rbx+GD.shared], ecx
.maybe_cached:
        test    eax, 8
        jz      .next_type
        cmp     dword [rbx+GD.cached], 0
        jge     .next_type
        mov     [rbx+GD.cached], ecx
.next_type:
        inc     ecx
        jmp     .type
.types:
        cmp     dword [rbx+GD.cached], 0
        jge     .cached
        mov     eax, [rbx+GD.shared]
        mov     [rbx+GD.cached], eax
.cached:
        mov     eax, [rbx+GD.local]
        or      eax, [rbx+GD.shared]
        jns     .memory
        mov     dword [rbx+GD.usable], 0
.memory:
        ; a queue that calculates, if possible one that does not draw
        mov     dword [vk_word], 16
        lea     rcx, [vk_word]
        lea     rdx, [vk_queues]
        VK      GetPhysicalDeviceQueueFamilyProperties, r12, rcx, rdx
        mov     dword [rbx+GD.family], -1
        xor     ecx, ecx
        lea     rdx, [vk_queues]
.family:
        cmp     ecx, [vk_word]
        jae     .families
        mov     eax, [rdx]
        and     eax, 3
        cmp     eax, 2
        je      .family_set
        cmp     eax, 3
        jne     .next_family
        cmp     dword [rbx+GD.family], 0
        jge     .next_family
        mov     [rbx+GD.family], ecx
        jmp     .next_family
.family_set:
        mov     [rbx+GD.family], ecx
        jmp     .families
.next_family:
        add     rdx, 24
        inc     ecx
        jmp     .family
.families:
        cmp     dword [rbx+GD.family], 0
        jge     .counted
        mov     dword [rbx+GD.usable], 0
.counted:
        call    gpu_look_coop
        inc     dword [gpu_n]
.ret:
        RESTORE rbx, rbp, r12
        ret

; Can its subgroups multiply matrices, and which ones?  rbx = GD, r12 = device; changes rbp
gpu_look_coop:
        mov     dword [rbx+GD.coop], 0
        cmp     dword [opt_no_coop], 0
        jne     .ret
        cmp     qword [imp_vkCoop], 0
        je      .ret
        mov     eax, 1000059000
        call    vk_new
        lea     rcx, [vk_more]
        mov     [rdx+8], rcx
        mov     dword [rcx], 51
        lea     rax, [rcx+512]
        mov     [rcx+8], rax
        mov     dword [rax], 1000506000
        lea     rcx, [rax+64]
        mov     [rax+8], rcx
        mov     dword [rcx], 1000225002
        VK      GetPhysicalDeviceFeatures2, r12, rdx
        lea     rdx, [vk_more]
        mov     eax, [rdx+44]                   ; floats of 16 bits,
        and     eax, [rdx+180]                  ;   the model of memory,
        and     eax, [rdx+512+16]               ;   the matrices,
        and     eax, [rdx+512+64+20]            ;   full subgroups
        jz      .ret
        mov     ebp, [rdx+512+64+16]            ; (their size can be chosen)
        mov     eax, 1000059001
        call    vk_new
        lea     rcx, [vk_more]
        mov     [rdx+8], rcx
        mov     dword [rcx], 1000225000
        VK      GetPhysicalDeviceProperties2, r12, rdx
        mov     eax, [rbx+GD.subgroup]
        mov     [rbx+GD.coop_sub], eax
        mov     dword [rbx+GD.coop_pin], 0
        cmp     dword [rbx+GD.vendor], 0x8086   ; Intel has them with 16 only (or 8)
        jne     .size
        test    ebp, ebp
        jz      .ret
        lea     rdx, [vk_more]
        mov     eax, 16
        cmp     eax, [rdx+16]
        jb      .ret
        cmp     eax, [rdx+20]
        ja      .ret
        mov     [rbx+GD.coop_sub], eax
        mov     dword [rbx+GD.coop_pin], 1
.size:
        lea     rdi, [vk_coops]
        mov     ecx, 64*56/8
        xor     eax, eax
        rep     stosq
        lea     rdi, [vk_coops]
        xor     ecx, ecx
.kind:
        mov     dword [rdi+rcx], 1000506001
        add     ecx, 56
        cmp     ecx, 64*56
        jb      .kind
        mov     dword [vk_word], 64
        lea     rcx, [vk_word]
        VK      Coop, r12, rcx, rdi
        test    eax, eax
        js      .ret
        lea     rdi, [vk_coops]
        mov     ebp, [vk_word]
        ; the best are floats of 16 bits with sums of 32; else with sums of 16 that go to matrices with 32
.one:
        dec     ebp
        js      .ret
        cmp     dword [rdi+48], 3               ; for a subgroup
        jne     .next
        cmp     dword [rdi+44], 0
        jne     .next
        mov     eax, [rdi+28]                   ; both factors with 16 bits
        or      eax, [rdi+32]
        jnz     .next
        mov     eax, [rdi+36]
        cmp     eax, [rdi+40]
        jne     .next
        cmp     eax, 1
        ja      .next
        mov     r8d, 1
        je      .kind_known
        mov     r8d, 3
        lea     rsi, [vk_coops]                 ; are there sums of that size with 32 bits?
        mov     ecx, [vk_word]
.wide:
        cmp     dword [rsi+48], 3
        jne     .next_wide
        cmp     dword [rsi+40], 1
        jne     .next_wide
        mov     eax, [rsi+16]
        cmp     eax, [rdi+16]
        jne     .next_wide
        mov     eax, [rsi+20]
        cmp     eax, [rdi+20]
        jne     .next_wide
        mov     r8d, 2
.next_wide:
        add     rsi, 56
        dec     ecx
        jnz     .wide
.kind_known:
        ; 64 x 64 results have to be divided among 64 invocations
        mov     r9d, [rdi+16]
        mov     r10d, [rdi+20]
        mov     r11d, [rdi+24]
        mov     eax, 64
        xor     edx, edx
        div     r9d
        test    edx, edx
        jnz     .next
        mov     esi, eax                        ; matrices below each other
        mov     eax, 64
        div     r10d
        test    edx, edx
        jnz     .next
        mov     eax, 64
        div     r11d
        test    edx, edx
        jnz     .next
        mov     eax, [rbx+GD.coop_sub]          ; results of a subgroup
        shl     eax, 6
        mov     ecx, r9d
        imul    ecx, r10d
        div     ecx
        test    edx, edx
        jnz     .next
        cmp     eax, 32
        ja      .next
        div     esi
        test    edx, edx
        jnz     .next
        test    eax, eax
        jz      .next
        mov     eax, ecx                        ; of an invocation
        div     dword [rbx+GD.coop_sub]
        test    edx, edx
        jnz     .next
        test    eax, eax
        jz      .next
        mov     eax, 64
        div     dword [rbx+GD.coop_sub]
        test    edx, edx
        jnz     .next
        imul    eax, ecx                        ; memory
        lea     eax, [rax*4+2*2*64*GPU_TILE_ROW]
        cmp     eax, [rbx+GD.shareable]
        ja      .next
        cmp     dword [rbx+GD.coop], 0
        je      .take
        cmp     r8d, [rbx+GD.coop]              ; better than what we have?
        ja      .next
        jb      .take
        mov     eax, [rbx+GD.cm]
        imul    eax, [rbx+GD.cn]
        imul    eax, [rbx+GD.ck]
        imul    ecx, r11d
        cmp     ecx, eax
        jbe     .next
.take:
        mov     [rbx+GD.coop], r8d
        mov     [rbx+GD.cm], r9d
        mov     [rbx+GD.cn], r10d
        mov     [rbx+GD.ck], r11d
.next:
        add     rdi, 56
        jmp     .one
.ret:
        ret

; The numbers J for programs that multiply matrices with subgroups (jit_j[0..7] are set).  rdi = GD
gpu_coop_j:
        lea     r8, [jit_j]
        mov     dword [r8+28*4], 1
        mov     eax, [rdi+GD.coop]
        mov     [r8+21*4], eax
        mov     r9d, [rdi+GD.cm]
        mov     [r8+16*4], r9d
        mov     r10d, [rdi+GD.cn]
        mov     [r8+17*4], r10d
        mov     [r8+29*4], r10d
        mov     ecx, [rdi+GD.ck]
        mov     [r8+18*4], ecx
        mov     dword [r8+20*4], GPU_TILE_ROW
        mov     eax, 64
        xor     edx, edx
        div     r9d
        mov     [r8+22*4], eax
        mov     r11d, eax
        imul    r9d, r10d
        mov     [r8+25*4], r9d
        mov     ecx, [rdi+GD.coop_sub]
        mov     [r8+27*4], ecx
        mov     eax, r9d
        div     ecx
        mov     [r8+26*4], eax
        mov     eax, 64
        div     ecx
        imul    eax, r9d
        mov     [r8+4], eax
        mov     eax, ecx
        shl     eax, 6
        div     r9d
        mov     [r8+19*4], eax
        div     r11d
        mov     [r8+23*4], eax
        ret

%macro VKTRY 0-1 .failed                ; the result of the last call must be 0
        mov     [vk_error], eax
        test    eax, eax
        jnz     %1
%endmacro

; Makes a device ready.  rdi = GD -> eax = 1, or 0: it does not work
gpu_start:
        SAVE    rbx, r12
        mov     rbx, rdi
        cmp     qword [rbx+GD.device], 0
        jne     .works
        cmp     dword [rbx+GD.usable], 0
        je      .failed
        mov     eax, 3
        call    vk_new
        lea     rcx, [vk_more]
        mov     [rdx+8], rcx
        mov     dword [rcx], 49
        mov     dword [rcx+16], 1
        lea     rax, [rcx+128]
        mov     [rcx+8], rax
        mov     dword [rax], 51
        mov     dword [rax+168], 1
        mov     dword [rdx+20], 1
        cmp     dword [rbx+GD.coop], 0
        je      .no_coop
        mov     dword [rax+44], 1
        mov     dword [rax+180], 1
        lea     r8, [rcx+512]
        mov     [rax+8], r8
        mov     dword [r8], 1000506000
        mov     dword [r8+16], 1
        lea     r9, [r8+64]
        mov     [r8+8], r9
        mov     dword [r9], 1000225002
        mov     eax, [rbx+GD.coop_pin]
        mov     [r9+16], eax
        mov     dword [r9+20], 1
        lea     r8, [vk_extend]
        lea     rax, [vk_ext_coop]
        mov     [r8], rax
        lea     rax, [vk_ext_size]
        mov     [r8+8], rax
        mov     dword [rdx+48], 2
        mov     [rdx+56], r8
.no_coop:
        lea     rax, [rdx+72]
        mov     [rdx+24], rax
        mov     dword [rax], 2
        mov     ecx, [rbx+GD.family]
        mov     [rax+20], ecx
        mov     dword [rax+24], 1
        lea     rcx, [vk_one]
        mov     [rax+32], rcx
        lea     rcx, [rbx+GD.device]
        VK      CreateDevice, qword [rbx+GD.phys], rdx, 0, rcx
        VKTRY
        mov     r12, [rbx+GD.device]
        mov     eax, [rbx+GD.family]
        lea     rcx, [rbx+GD.queue]
        VK      GetDeviceQueue, r12, rax, 0, rcx
        mov     eax, 39                         ; commands, that can be written again
        call    vk_new
        mov     dword [rdx+16], 2
        mov     ecx, [rbx+GD.family]
        mov     [rdx+20], ecx
        lea     rcx, [rbx+GD.cmd_pool]
        VK      CreateCommandPool, r12, rdx, 0, rcx
        VKTRY
        mov     rdi, rbx
        lea     rsi, [rbx+GD.cmd]
        call    gpu_cmd_new
        VKTRY
        mov     eax, 8
        call    vk_new
        lea     rcx, [rbx+GD.fence]
        VK      CreateFence, r12, rdx, 0, rcx
        VKTRY
        mov     eax, 30                         ; 128 bytes for each program
        call    vk_new
        mov     dword [rdx+32], 1
        lea     rax, [rdx+48]
        mov     [rdx+40], rax
        mov     dword [rax], 0x20
        mov     dword [rax+8], 128
        lea     rcx, [rbx+GD.layout]
        VK      CreatePipelineLayout, r12, rdx, 0, rcx
        VKTRY
.works:
        mov     eax, 1
        RESTORE rbx, r12
        ret
.failed:
        xor     eax, eax
        RESTORE rbx, r12
        ret

gpu_cmd_new:                            ; rdi = GD, rsi = where the commands go -> eax = 0
        push    rsi
        mov     eax, 40
        call    vk_new
        mov     rax, [rdi+GD.cmd_pool]
        mov     [rdx+16], rax
        mov     dword [rdx+28], 1
        pop     rsi
        VK      AllocateCommandBuffers, qword [rdi+GD.device], rdx, rsi
        ret

; rdi = GD, rsi = bytes, edx = GPU_OWN, GPU_BOTH or GPU_READ, rcx = GM to fill -> eax = 1, 0 = there is not so much
GPU_OWN         equ 0                   ; the memory of the device,
GPU_BOTH        equ 1                   ;   memory that we write,
GPU_READ        equ 2                   ;   or read
gpu_alloc:
        SAVE    rbx, rbp, r12, r13, r14
        mov     rbx, rdi
        mov     r12, rcx
        mov     ebp, edx
        add     rsi, 255
        and     rsi, -256
        mov     [r12+GM.size], rsi
        mov     [gpu_asked], rsi
        mov     r13, [rbx+GD.device]
        mov     eax, 12
        call    vk_new
        mov     rax, [r12+GM.size]
        mov     [rdx+24], rax
        mov     dword [rdx+32], 0x20023         ; copied from and to, used by programs through its address
        lea     rcx, [r12+GM.buffer]
        VK      CreateBuffer, r13, rdx, 0, rcx
        VKTRY
        lea     rcx, [vk_queues]
        VK      GetBufferMemoryRequirements, r13, qword [r12+GM.buffer], rcx
        mov     ecx, [rbx+GD.local]
        cmp     ebp, GPU_BOTH
        cmove   ecx, [rbx+GD.shared]
        cmp     ebp, GPU_READ
        cmove   ecx, [rbx+GD.cached]
        mov     r14d, ecx
        mov     eax, 5
        call    vk_new
        lea     rax, [vk_more]
        mov     [rdx+8], rax
        mov     dword [rax], 1000060000
        mov     dword [rax+16], 2
        mov     rax, [vk_queues]
        mov     [rdx+16], rax
        mov     [rdx+24], r14d
        lea     rcx, [r12+GM.memory]
        VK      AllocateMemory, r13, rdx, 0, rcx
        VKTRY   .no_memory
        VK      BindBufferMemory, r13, qword [r12+GM.buffer], qword [r12+GM.memory], 0
        VKTRY   .no_memory
        mov     qword [r12+GM.map], 0
        cmp     ebp, GPU_OWN
        jne     .map
        mov     rax, [r12+GM.size]
        add     [rbx+GD.taken], rax
        cmp     dword [rbx+GD.direct], 0
        je      .mapped
.map:
        lea     rcx, [r12+GM.map]
        VK      MapMemory, r13, qword [r12+GM.memory], 0, -1, 0, rcx
        VKTRY   .no_memory
.mapped:
        mov     eax, 1000244001
        call    vk_new
        mov     rax, [r12+GM.buffer]
        mov     [rdx+16], rax
        VK      GetBufferDeviceAddress, r13, rdx
        mov     [r12+GM.address], rax
        cmp     ebp, GPU_OWN
        jne     .clean
        call    gpu_wipe
.clean:
        mov     eax, 1
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret
.no_memory:
        VK      FreeMemory, r13, qword [r12+GM.memory], 0
        VK      DestroyBuffer, r13, qword [r12+GM.buffer], 0
.failed:
        xor     eax, eax
        mov     rdi, r12
        mov     ecx, GM_size / 8
        rep     stosq
        jmp     .ret

; New memory of a device has what was there before.  Attention reads more cells of its cache than are filled, and
; gives them no weight: which is nothing only as long as none of them is "not a number".  rbx = GD, r12 = GM
gpu_wipe:
        mov     rdi, [r12+GM.map]
        test    rdi, rdi
        jz      .command
        mov     rcx, [r12+GM.size]
        shr     rcx, 2
        xor     eax, eax
        rep     stosd
        ret
.command:
        mov     rdi, rbx
        mov     rsi, [rbx+GD.cmd]
        call    gpu_begin
        VK      CmdFillBuffer, qword [rbx+GD.cmd], qword [r12+GM.buffer], 0, -1, 0
        VK      EndCommandBuffer, qword [rbx+GD.cmd]
        call    gpu_check
        mov     rdi, rbx
        mov     rsi, [rbx+GD.cmd]
        jmp     gpu_submit

gpu_release:                            ; rdi = GD, rsi = GM
        SAVE    rbx, r12
        mov     rbx, rdi
        mov     r12, rsi
        cmp     qword [r12+GM.buffer], 0
        je      .ret
        VK      DestroyBuffer, qword [rbx+GD.device], qword [r12+GM.buffer], 0
        VK      FreeMemory, qword [rbx+GD.device], qword [r12+GM.memory], 0
        mov     rdi, r12
        mov     ecx, GM_size / 8
        xor     eax, eax
        rep     stosq
.ret:
        RESTORE rbx, r12
        ret

gpu_begin:                              ; rdi = GD, rsi = commands: they are written from here on (again)
        mov     eax, 42
        call    vk_new
        VK      BeginCommandBuffer, rsi, rdx
        jmp     gpu_check
gpu_submit:                             ; rdi = GD, rsi = commands: does them, and waits
        SAVE    rbx
        mov     rbx, rdi
        lea     rcx, [vk_cmds]
        mov     [rcx], rsi
        mov     eax, 4
        call    vk_new
        mov     dword [rdx+40], 1
        mov     [rdx+48], rcx
        VK      QueueSubmit, qword [rbx+GD.queue], 1, rdx, qword [rbx+GD.fence]
        call    gpu_check
        lea     rcx, [rbx+GD.fence]
        VK      WaitForFences, qword [rbx+GD.device], 1, rcx, 1, -1
        call    gpu_check
        lea     rcx, [rbx+GD.fence]
        VK      ResetFences, qword [rbx+GD.device], 1, rcx
        RESTORE rbx
        ret
gpu_check:                              ; eax = what a function said
        test    eax, eax
        js      .bad
        ret
.bad:
        mov     [vk_error], eax
        call    fail_begin
        PRINT   "the graphics processor stopped working (Vulkan error "
        mov     edi, [vk_error]
        neg     edi
        call    out_dec
        PRINT   ")"
        jmp     fail_end

; ---- memory that is filled --------------------------------------------------

; Where bytes for a piece of memory can be written now.  rdi = GD, rsi = GM, rdx = from which byte on
; -> rax = the place; at most GPU_LAPS bytes.  When they are there: gpu_filled, with their number in rcx
gpu_place:
        mov     rax, [rsi+GM.map]
        test    rax, rax
        jz      .lap
        add     rax, rdx
        ret
.lap:
        mov     rax, [rdi+GD.lap]
        test    rax, rax
        jz      .new
        mov     rax, [rax+GM.map]
        ret
.new:
        SAVE    rbx, r12
        mov     rbx, rdi
        mov     edi, GM_size
        call    plat_alloc
        mov     r12, rax
        mov     rdi, rbx
        mov     esi, GPU_LAPS
        mov     edx, GPU_BOTH
        mov     rcx, rax
        call    gpu_alloc
        test    eax, eax
        jz      .none
        mov     [rbx+GD.lap], r12
        mov     rax, [r12+GM.map]
        RESTORE rbx, r12
        ret
.none:
        DIE     "there is no memory for copies to the graphics processor"

gpu_filled:                             ; rdi = GD, rsi = GM, rdx = from which byte on, rcx = bytes
        cmp     qword [rsi+GM.map], 0
        jne     .ret
        SAVE    rbx, rbp, r12, r13
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13, rdx
        mov     rbp, rcx
        mov     rsi, [rbx+GD.cmd]
        call    gpu_begin
        lea     rdx, [vk_info]
        mov     qword [rdx], 0
        mov     [rdx+8], r13
        mov     [rdx+16], rbp
        mov     rax, [rbx+GD.lap]
        VK      CmdCopyBuffer, qword [rbx+GD.cmd], qword [rax+GM.buffer], qword [r12+GM.buffer], 1, rdx
        VK      EndCommandBuffer, qword [rbx+GD.cmd]
        call    gpu_check
        mov     rdi, rbx
        mov     rsi, [rbx+GD.cmd]
        call    gpu_submit
        RESTORE rbx, rbp, r12, r13
.ret:
        ret

gpu_fetch:                              ; rdi = GD, rsi = GM, rdx = from which byte on, rcx = bytes (at most GPU_LAPS)
        mov     rax, [rsi+GM.map]       ;   -> rax = where we can read them
        test    rax, rax
        jz      .copy
        cmp     dword [rdi+GD.kind], 1  ; (through a bus that takes very long)
        jne     .copy
        add     rax, rdx
        ret
.copy:
        SAVE    rbx, rbp, r12, r13
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13, rdx
        mov     rbp, rcx
        cmp     qword [rbx+GD.back], 0
        jne     .there
        mov     edi, GM_size
        call    plat_alloc
        mov     [rbx+GD.back], rax
        mov     rdi, rbx
        mov     esi, GPU_LAPS
        mov     edx, GPU_READ
        mov     rcx, rax
        call    gpu_alloc
        test    eax, eax
        jz      gpu_place.none
.there:
        mov     rdi, rbx
        mov     rsi, [rbx+GD.cmd]
        call    gpu_begin
        lea     rdx, [vk_info]
        mov     [rdx], r13
        mov     qword [rdx+8], 0
        mov     [rdx+16], rbp
        mov     rax, [rbx+GD.back]
        VK      CmdCopyBuffer, qword [rbx+GD.cmd], qword [r12+GM.buffer], qword [rax+GM.buffer], 1, rdx
        VK      EndCommandBuffer, qword [rbx+GD.cmd]
        call    gpu_check
        mov     rdi, rbx
        mov     rsi, [rbx+GD.cmd]
        call    gpu_submit
        mov     rax, [rbx+GD.back]
        mov     rax, [rax+GM.map]
        RESTORE rbx, rbp, r12, r13
        ret

gpu_free:                               ; rdi = GD -> rax = bytes of its memory that nobody uses
        SAVE    rbx
        mov     rbx, rdi
        mov     eax, 1000059006
        call    vk_new
        lea     rax, [vk_more]
        mov     [rdx+8], rax
        mov     dword [rax], 1000237000         ; (not every driver knows this one, then it leaves zeros there)
        VK      GetPhysicalDeviceMemoryProperties2, qword [rbx+GD.phys], rdx
        mov     ecx, [rbx+GD.heap_n]
        lea     rdx, [vk_more+16]
        mov     rax, [rdx+rcx*8]
        test    rax, rax
        jz      .guess
        sub     rax, [rdx+rcx*8+16*8]
        jns     .ret
        xor     eax, eax
        jmp     .ret
.guess:
        mov     rax, [rbx+GD.heap]
        mov     rcx, rax
        shr     rcx, 3
        sub     rax, rcx
        sub     rax, [rbx+GD.taken]
        jns     .ret
        xor     eax, eax
.ret:
        RESTORE rbx
        ret

; ---- programs ----------------------------------------------------------------

; The pipeline of a program.  rdi = GD, rsi = program, rdx = its part 0 or 0; jit_j[0..7] are set -> rax
gpu_pipe:
        SAVE    rbx, rbp, r12, r13, r14
        mov     rbx, rdi
        mov     r12, rsi
        mov     r13, rdx
        lea     r14, [rbx+GD.pipes]
        mov     ebp, [rbx+GD.count]
.look:
        test    ebp, ebp
        jz      .new
        mov     rdx, [r14]
        cmp     [rdx+GK.program], r12
        jne     .other
        cmp     [rdx+GK.part], r13
        jne     .other
        lea     rsi, [jit_j]
        lea     rdi, [rdx+GK.j]
        mov     ecx, 8
        repe    cmpsd
        jne     .other
        mov     rax, [r14+8]
        jmp     .ret
.other:
        add     r14, 16
        dec     ebp
        jmp     .look
.new:
        cmp     dword [rbx+GD.count], GPU_PIPES
        jae     jt_bad
        mov     edi, GK_size
        call    plat_alloc
        mov     [r14], rax
        mov     [rax+GK.program], r12
        mov     [rax+GK.part], r13
        lea     rsi, [jit_j]
        lea     rdi, [rax+GK.j]
        mov     ecx, 8
        rep     movsd
        mov     [jt_subs], r13
        mov     rdi, r12
        call    spv_make
%ifdef GPU_SEE                          ; for spirv-val and the like
        SAVE    rax, rdx
        mov     rsi, rax
        call    gpu_see
        RESTORE rax, rdx
%endif
        mov     rcx, rax
        mov     r8d, edx
        mov     eax, 16
        call    vk_new
        mov     [rdx+24], r8
        mov     [rdx+32], rcx
        lea     rcx, [vk_cmds]
        VK      CreateShaderModule, qword [rbx+GD.device], rdx, 0, rcx
        call    gpu_check
        mov     r12, [vk_cmds]
        mov     eax, 29
        call    vk_new
        mov     dword [rdx+24], 18
        mov     dword [rdx+44], 0x20
        cmp     dword [jit_j+28*4], 0
        je      .any_size
        mov     dword [rdx+40], 2               ; full subgroups
        cmp     dword [rbx+GD.coop_pin], 0
        je      .any_size
        lea     rax, [rdx+256]
        mov     [rdx+32], rax
        mov     dword [rax], 1000225001
        mov     ecx, [rbx+GD.coop_sub]
        mov     [rax+16], ecx
.any_size:
        mov     [rdx+48], r12
        lea     rax, [rdx+128]
        mov     dword [rax], 'main'
        mov     [rdx+56], rax
        mov     rax, [rbx+GD.layout]
        mov     [rdx+72], rax
        lea     rcx, [r14+8]
        VK      CreateComputePipelines, qword [rbx+GD.device], 0, 1, rdx, 0, rcx
        call    gpu_check
        VK      DestroyShaderModule, qword [rbx+GD.device], r12, 0
        inc     dword [rbx+GD.count]
        mov     rax, [r14+8]
.ret:
        RESTORE rbx, rbp, r12, r13, r14
        ret

command_devices:
        call    gpu_open
        test    eax, eax
        jnz     .some
        PRINT   "no graphics processor with Vulkan was found", VK_HINT, 10
        jmp     .ret
.some:
        xor     ebx, ebx
        lea     r12, [gpus]
.device:
        mov     edi, ebx
        call    out_dec
        PRINT   ": "
        lea     rdi, [r12+GD.name]
        call    out_z
        PRINT   ", "
        mov     rdi, [r12+GD.heap]
        shr     rdi, 20
        call    out_dec
        PRINT   " MiB"
        cmp     dword [r12+GD.kind], 1
        jne     .own
        PRINT   " (the memory of the computer)"
.own:
        cmp     dword [r12+GD.coop], 0
        je      .plain
        PRINT   ", matrix units"
.plain:
        cmp     dword [r12+GD.usable], 0
        jne     .next
        PRINT   ": its driver is too old for this program"
.next:
        PRINT   10
        add     r12, GD_size
        inc     ebx
        cmp     ebx, [gpu_n]
        jb      .device
.ret:
        call    out_flush
        xor     edi, edi
        jmp     plat_exit
%else
command_devices:
        PRINT   "graphics processors are found on Windows and Linux only so far", 10
        call    out_flush
        xor     edi, edi
        jmp     plat_exit
gpu_prepare:
        ret
%endif
