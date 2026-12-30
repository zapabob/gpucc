// Exercise the installed Strata reader and the exact CMake decoder target.
// The fixture contains only a synthetic manifest, with no model data.
#include "strata/artifact/strata_reader.hpp"
#include <cstdio>
#include <cstring>
#include <fstream>

int main() {
    using namespace strata::artifact;
    const char* path="gpucc-synthetic-manifest.strata";
    const unsigned char compressed[]={
        0x28,0xb5,0x2f,0xfd,0x60,0x40,0x07,0x25,0x02,0x00,0x12,0xc4,
        0x0e,0x17,0x80,0xc5,0xe9,0xc1,0xb8,0x70,0xef,0x14,0x7f,0xf8,
        0xe8,0x27,0x42,0x30,0x64,0xae,0xa2,0x20,0x50,0x1b,0x32,0x67,
        0x04,0x81,0x99,0xef,0x95,0x18,0x29,0x95,0x7d,0x6e,0x16,0xb3,
        0x7d,0x67,0x11,0x54,0x88,0x4f,0x20,0xdc,0x0d,0x55,0xd3,0xe3,
        0x73,0x36,0x95,0x03,0x42,0x0b,0x5b,0xdf,0x05,0xc2,0x0e,0x08,
        0x01,0x00,0xcf,0xff,0x0f,0xa0,
    };
    unsigned char page[STRATA_PAGE_SIZE]={'S','T','R','A','T','A',0,1};
    const uint16_t count=STRATA_NUM_SECTIONS;
    std::memcpy(page+14,&count,sizeof count);
    for (uint32_t i=0;i<count;++i) {
        StrataSectionEntry section{};
        section.section_id=i;
        if (!i) {
            section.file_offset=sizeof page;
            section.byte_length=sizeof compressed;
        }
        std::memcpy(page+STRATA_TABLE_OFFSET_4K+i*sizeof section,&section,sizeof section);
    }
    std::ofstream out(path,std::ios::binary);
    out.write(reinterpret_cast<const char*>(page),sizeof page);
    out.write(reinterpret_cast<const char*>(compressed),sizeof compressed);
    out.close();
    if (!out) return 1;
    StrataFileReader reader;
    std::string error;
    if (!reader.open(path,error)) {
        std::fprintf(stderr,"StrataFileReader: %s\n",error.c_str());
        return 2;
    }
    const std::string expected=R"({"arch":"gpucc_test","layers":32,"format":"strata","padding":")"
        +std::string(2048,'x')+"\"}";
    if (reader.manifest_json()!=expected) return 3;
    std::printf("StrataFileReader manifest matched %zu bytes\n",expected.size());
}
