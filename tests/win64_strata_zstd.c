#include <stdio.h>
#include <string.h>
#include "zstd.h"

// A two-block frame compressed with ZSTD_compress(..., 3). The last
// repetition is deliberately truncated at the uncompressed size.
static const unsigned char frame[] = {
    0x28,0xb5,0x2f,0xfd,0xa0,0,0,4,0,0xd4,1,0,4,3,
    123,34,110,97,109,101,34,58,34,116,101,110,115,111,114,34,44,34,115,104,97,112,101,34,58,91,49,48,50,52,44,54,52,93,44,34,108,97,121,101,114,115,34,58,51,50,125,10,
    1,0,0xd0,0xfc,0x3f,0x73,5,5,0x4d,0,0,8,0x34,1,0,0xfc,0xff,0x39,0x10,2
};
static unsigned char bytes[262144];

static int matches(void) {
    static const char sample[]="{\"name\":\"tensor\",\"shape\":[1024,64],\"layers\":32}\n";
    for (size_t i=0;i<sizeof bytes;++i)
        if (bytes[i]!=sample[i%(sizeof sample-1)]) return 0;
    return 1;
}

int main(void) {
    if (ZSTD_findFrameCompressedSize(frame,sizeof frame)!=sizeof frame ||
        ZSTD_getFrameContentSize(frame,sizeof frame)!=sizeof bytes) return 1;
    if (ZSTD_decompress(bytes,sizeof bytes,frame,sizeof frame)!=sizeof bytes || !matches()) return 2;
    if (!ZSTD_isError(ZSTD_decompress(bytes,sizeof bytes,frame,sizeof frame-1))) return 3;

    memset(bytes,0,sizeof bytes);
    ZSTD_DCtx *ctx=ZSTD_createDCtx();
    if (!ctx) return 4;
    ZSTD_inBuffer in={frame,sizeof frame,0};
    ZSTD_outBuffer out={bytes,0,0};
    size_t remaining=1;
    while (remaining && out.size<sizeof bytes) {
        out.size+=8192;
        remaining=ZSTD_decompressStream(ctx,&out,&in);
        if (ZSTD_isError(remaining)) break;
    }
    ZSTD_freeDCtx(ctx);
    if (remaining || in.pos!=sizeof frame || out.pos!=sizeof bytes || !matches()) return 5;
    puts("Strata Zstd one-shot, truncated and streaming frames PASS (262144 bytes)");
    return 0;
}
