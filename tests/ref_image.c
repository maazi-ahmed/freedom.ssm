/* Reference for the tests of the picture decoders: what llama.cpp's image loader makes of a file.
 *   ref_image IN OUT      IN: a picture; OUT: two 32-bit numbers (width, height) and the RGB bytes
 *   ref_image -l LIST     the same for every line "IN OUT" of LIST, one process for thousands of files
 * A file that is refused gives no OUT.  Built from upstream's vendor/wuffs:
 *   gcc -O2 -IU -include U/wuffs-config.h tests/ref_image.c U/wuffs-image.c U/wuffs-v0.4-impl.c -o ref_image
 * with U = upstream's vendor/wuffs.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "wuffs-image.h"

static void one(const char *in, const char *out) {
    FILE *f = fopen(in, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *data = malloc(n > 0 ? n : 1);
    if (fread(data, 1, n, f) != (size_t)n) n = 0;
    fclose(f);
    int w = 0, h = 0;
    unsigned char *pix = wuffs_image_load_rgb_from_memory(data, n, &w, &h);
    free(data);
    if (!pix) return;
    f = fopen(out, "wb");
    if (f) {
        fwrite(&w, 4, 1, f);
        fwrite(&h, 4, 1, f);
        fwrite(pix, 1, (size_t)w * h * 3, f);
        fclose(f);
    }
    wuffs_image_free(pix);
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "-l")) {
        static char line[4096], a[2048], b[2048];
        FILE *f = fopen(argv[2], "r");
        if (!f) return 1;
        while (fgets(line, sizeof line, f))
            if (sscanf(line, "%2047s %2047s", a, b) == 2) one(a, b);
        fclose(f);
        return 0;
    }
    if (argc != 3) return 2;
    one(argv[1], argv[2]);
    return 0;
}
