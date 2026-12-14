/* Part of vulkan_hal.c (included there): kernels. */
/* ---- kernels: SPIR-V per kernel; parameters are the push-constant block's members ---- */
typedef struct { const char *name; const uint8_t *spv; size_t len; } Entry;
typedef struct { const Entry *e; size_t n; } Module;
enum { MAXP = 24, MAXPIPE = 64 };
typedef struct { uint32_t key[4]; VkPipeline p; } Pipe;
typedef struct {
    VkShaderModule sm;
    VkPipelineLayout layout;
    int n;
    uint32_t off[MAXP], push;
    uint8_t size[MAXP];
    Pipe pipes[MAXPIPE];
    int npipes;
    bool coop, coop_f16, traced; /* uses cooperative matrices (int8 / f16); first launch logged */
    char name[64];
} Func;

void *zinc_vk_load(const Entry *e, size_t n) {
    if (!dev) return NULL;
    Module *m = malloc(sizeof *m);
    m->e = e, m->n = n;
    return m;
}
void zinc_vk_unload_module(void *m) { free(m); }

/* the push-constant struct: each member's offset and byte size (pointers are 8) */
static bool reflect(const uint32_t *w, size_t nw, Func *f) {
    enum { MAXID = 1 << 16 };
    if (nw < 5 || w[0] != 0x07230203 || w[3] > MAXID) return false;
    uint32_t bound = w[3];
    uint8_t *sz = calloc(bound, 1);
    uint32_t *ptr_to = calloc(bound, 4), pc_struct = 0, *offs = calloc(MAXP, 4);
    bool *is_struct = calloc(bound, 1);
    bool *is_f16 = calloc(bound, 1);
    uint32_t members[MAXP] = { 0 }, nm = 0, pc_ptr = 0;
    for (size_t i = 5; i < nw;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > nw) break;
        const uint32_t *a = w + i + 1;
        if (op == 21 || op == 22) {
            sz[a[0]] = (uint8_t)(a[1] / 8);                                       /* OpTypeInt/Float */
            if (op == 22 && a[1] == 16) is_f16[a[0]] = true;
        } else if (op == 32) sz[a[0]] = 8, ptr_to[a[0]] = a[2] | (a[1] == 9 ? 0x80000000u : 0); /* OpTypePointer */
        else if (op == 30) is_struct[a[0]] = true;                                /* OpTypeStruct */
        else if (op == 59 && a[2] == 9) pc_ptr = a[0];                            /* OpVariable PushConstant */
        else if (op == 17 && a[0] == 6022) f->coop = true;                        /* OpCapability CooperativeMatrixKHR */
        else if (op == 4456 && a[1] < bound && is_f16[a[1]]) f->coop_f16 = true;  /* OpTypeCooperativeMatrixKHR(f16) */
        i += len;
    }
    if (pc_ptr) pc_struct = ptr_to[pc_ptr] & 0x7fffffff;
    for (size_t i = 5; i < nw && pc_struct;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        const uint32_t *a = w + i + 1;
        if (op == 30 && a[0] == pc_struct) {
            nm = len - 2;
            for (uint32_t k = 0; k < nm && k < MAXP; k++) members[k] = a[1 + k];
        }
        if (op == 72 && a[0] == pc_struct && a[2] == 35 && a[1] < MAXP) offs[a[1]] = a[3]; /* OpMemberDecorate Offset */
        i += len;
    }
    bool ok = nm <= MAXP;
    f->n = (int)(nm < MAXP ? nm : MAXP), f->push = 0;
    for (int k = 0; k < f->n; k++) {
        f->size[k] = sz[members[k]], f->off[k] = offs[k];
        ok = ok && (f->size[k] == 4 || f->size[k] == 8) && !is_struct[members[k]];
        if (offs[k] + f->size[k] > f->push) f->push = offs[k] + f->size[k];
    }
    free(sz), free(ptr_to), free(offs), free(is_struct), free(is_f16);
    return ok;
}

static const Entry *lookup(const Module *m, const char *name) {
    char dot[80];
    snprintf(dot, sizeof dot, "%s.dot", name);
    for (int pass = has_dot ? 0 : 1; pass < 2; pass++)
        for (size_t i = 0; i < m->n; i++)
            if (!strcmp(m->e[i].name, pass ? name : dot)) return &m->e[i];
    return NULL;
}

void *zinc_vk_get_func(void *mp, const char *name) {
    Module *m = mp;
    const Entry *e = m ? lookup(m, name) : NULL;
    if (!e) return NULL;
    uint32_t *w = malloc(e->len + 4);
    memcpy(w, e->spv, e->len);
    Func *f = calloc(1, sizeof *f);
    snprintf(f->name, sizeof f->name, "%s", name);
    bool ok = reflect(w, e->len / 4, f) && f->push <= props.properties.limits.maxPushConstantsSize;
    if (f->coop && !(f->coop_f16 ? has_coop_f16 : has_coop)) return free(w), free(f), NULL; /* (no cooperative matrices here) */
    if (!ok) fprintf(stderr, "zn: Vulkan kernel %s: parameters unreadable or over %u bytes\n", name, props.properties.limits.maxPushConstantsSize);
    VkShaderModuleCreateInfo si = { ST_SHADER_MODULE_CREATE_INFO, NULL, 0, e->len, w };
    VkPushConstantRange pr = { SHADER_STAGE_COMPUTE, 0, (f->push + 3) & ~3u };
    VkPipelineLayoutCreateInfo li = { ST_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 0, NULL, pr.size ? 1u : 0u, &pr };
    lock(&mu);
    ok = ok && vkCreateShaderModule(dev, &si, NULL, &f->sm) == 0 && vkCreatePipelineLayout(dev, &li, NULL, &f->layout) == 0;
    unlock(&mu);
    free(w);
    if (!ok) return free(f), NULL;
    return f;
}

int zinc_vk_param_sizes(void *fp, unsigned char *sizes) {
    Func *f = fp;
    if (!f) return -1;
    memcpy(sizes, f->size, (size_t)f->n);
    return f->n;
}

/* the pipeline for a block shape and shared size (specialization constants 0-3; 4: coop_k).
   The smem key is rounded up to a power of two words (at least 64, capped at the device limit):
   the shader's shared array is sized by that constant, so a larger array is safe, and a slowly
   growing smem (dflash attention) reuses one pipeline instead of creating one per round. */
static uint32_t smemWords(uint32_t smem) {
    uint32_t cap = props.properties.limits.maxComputeSharedMemorySize / 4;
    uint32_t w = (smem + 3) / 4;
    if (w < 64) w = 64;
    uint32_t p = 64;
    while (p < w) p <<= 1;
    return p < cap ? p : cap;
}
static int pipe_creations; /* test-only: pipelines created with a rounded smem key */
uint32_t zinc_vk_pipe_creations(void) { return (uint32_t)pipe_creations; }
static VkPipeline pipeline(Func *f, uint32_t bx, uint32_t by, uint32_t bz, uint32_t smem) {
    uint32_t key[4] = { bx, by, bz, smemWords(smem) };
    for (int i = 0; i < f->npipes; i++)
        if (!memcmp(f->pipes[i].key, key, sizeof key)) return f->pipes[i].p;
    uint32_t data[5] = { key[0], key[1], key[2], key[3], coop_k ? coop_k : 32 };
    VkSpecializationMapEntry me[5];
    for (uint32_t i = 0; i < 5; i++) me[i] = (VkSpecializationMapEntry){ i, 4 * i, 4 };
    VkSpecializationInfo spi = { 5, me, sizeof data, data };
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs = { ST_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, NULL, 32 };
    VkComputePipelineCreateInfo ci = { ST_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
                                       { ST_PIPELINE_SHADER_STAGE_CREATE_INFO, sg32 ? &rs : NULL, 0, SHADER_STAGE_COMPUTE, f->sm, "main", &spi },
                                       f->layout, 0, -1 };
    VkPipeline p = 0;
    if (vkCreateComputePipelines(dev, (uint64_t)0, 1, &ci, NULL, &p) != 0) {
        fprintf(stderr, "zn: Vulkan kernel %s did not build for block %ux%ux%u\n", f->name, bx, by, bz);
        return 0;
    }
    pipe_creations++;
    if (f->npipes == MAXPIPE) { /* keep up to 64 slots; past that, reuse the new one uncached (no destroy: a submitted command buffer may still use it) */
        static bool warned;
        if (!warned) { warned = true; fprintf(stderr, "zn: Vulkan kernel %s: over %d pipeline shapes, extra pipelines uncached\n", f->name, MAXPIPE); }
        return p;
    }
    memcpy(f->pipes[f->npipes].key, key, sizeof key);
    f->pipes[f->npipes++].p = p;
    return p;
}

/* ZINC_VK_TRACE=file: each kernel's name at its first launch, appended (test coverage) */
static void trace(Func *f) {
    const char *t = getenv("ZINC_VK_TRACE");
    FILE *o = t && *t ? fopen(t, "a") : NULL;
    if (o) fprintf(o, "%s\n", f->name), fclose(o);
    f->traced = true;
}

bool zinc_vk_launch(void *fp, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned smem, void *sp, void **params) {
    Func *f = fp;
    if (!dev || !f) return false;
    if (!gx || !gy || !gz) return true;
    const VkPhysicalDeviceLimits *l = &props.properties.limits;
    if (bx * by * bz > l->maxComputeWorkGroupInvocations || smem > l->maxComputeSharedMemorySize || gy > l->maxComputeWorkGroupCount[1] ||
        gz > l->maxComputeWorkGroupCount[2] || gx > l->maxComputeWorkGroupCount[0]) {
        fprintf(stderr, "zn: Vulkan launch of %s over the device's limits\n", f->name);
        lock(&mu);
        Stream *s = st(sp);
        if (s->cap) s->cap->failed = true;
        unlock(&mu);
        return false;
    }
    uint8_t push[256];
    for (int i = 0; i < f->n; i++) memcpy(push + f->off[i], params[i], f->size[i]);
    lock(&mu);
    Stream *s = st(sp);
    VkPipeline p = pipeline(f, bx, by, bz, smem);
    VkCommandBuffer cb = p ? cmd_compute(s) : NULL;
    if (cb) {
        if (!f->traced) trace(f);
        vkCmdBindPipeline(cb, BIND_COMPUTE, p);
        if (f->push) vkCmdPushConstants(cb, f->layout, SHADER_STAGE_COMPUTE, 0, (f->push + 3) & ~3u, push);
        vkCmdDispatch(cb, gx, gy, gz);
        after_compute(s);
    } else if (s->cap) {
        s->cap->failed = true;
    }
    unlock(&mu);
    return cb != NULL;
}
