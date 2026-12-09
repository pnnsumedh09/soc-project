#include "attention.h"
#include "attention_math.h"

void soc_attention_hw(const attn_word *keys, const attn_word *values,
    const float *query, const uint64_t *columns, float *output,
    unsigned ncols, unsigned nrows, float scale,
    unsigned &status, unsigned &signature) {
#pragma HLS INTERFACE m_axi port=keys offset=slave bundle=keys depth=32832 max_read_burst_length=64 num_read_outstanding=4
#pragma HLS INTERFACE m_axi port=values offset=slave bundle=values depth=32832 max_read_burst_length=64 num_read_outstanding=4
#pragma HLS INTERFACE m_axi port=query offset=slave bundle=input_r depth=2048 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=columns offset=slave bundle=input_r depth=513 max_read_burst_length=64
#pragma HLS INTERFACE m_axi port=output offset=slave bundle=output_r depth=2048 max_write_burst_length=64
#pragma HLS INTERFACE s_axilite port=keys bundle=control offset=0x10
#pragma HLS INTERFACE s_axilite port=values bundle=control offset=0x1c
#pragma HLS INTERFACE s_axilite port=query bundle=control offset=0x28
#pragma HLS INTERFACE s_axilite port=columns bundle=control offset=0x34
#pragma HLS INTERFACE s_axilite port=output bundle=control offset=0x40
#pragma HLS INTERFACE s_axilite port=ncols bundle=control offset=0x4c
#pragma HLS INTERFACE s_axilite port=nrows bundle=control offset=0x54
#pragma HLS INTERFACE s_axilite port=scale bundle=control offset=0x5c
#pragma HLS INTERFACE s_axilite port=status bundle=control offset=0x70
#pragma HLS INTERFACE s_axilite port=signature bundle=control offset=0x78
#pragma HLS INTERFACE s_axilite port=return bundle=control
    status=1; signature=SOC_ATTN_SIGNATURE;
    if (nrows==0 || nrows>SOC_ATTN_MAX_ROWS || ncols>SOC_ATTN_MAX_ROWS) return;
    float q[SOC_ATTN_Q_HEADS][64], k[8][64], v[8][64], dot[SOC_ATTN_Q_HEADS][16];
    uint16_t accum[SOC_ATTN_OUTPUT_ELEMENTS];
    float maxval[SOC_ATTN_Q_HEADS], sum[SOC_ATTN_Q_HEADS], ms[SOC_ATTN_Q_HEADS], vs[SOC_ATTN_Q_HEADS];
    bool rescale[SOC_ATTN_Q_HEADS];
#pragma HLS ARRAY_PARTITION variable=q cyclic factor=16 dim=2
#pragma HLS ARRAY_PARTITION variable=k cyclic factor=16 dim=2
#pragma HLS ARRAY_PARTITION variable=v cyclic factor=8 dim=2
#pragma HLS ARRAY_PARTITION variable=dot complete dim=2
#pragma HLS ARRAY_PARTITION variable=accum cyclic factor=8 dim=1
    init_query: for (int i=0;i<SOC_ATTN_OUTPUT_ELEMENTS;++i) {
#pragma HLS PIPELINE II=1
        q[i/64][i%64]=query[i]; accum[i]=0;
    }
    for (int h=0;h<SOC_ATTN_Q_HEADS;++h) {maxval[h]=-INFINITY;sum[h]=0;}
    attention_columns: for (unsigned col=0;col<ncols;++col) {
        uint64_t desc=columns[col];
        int row=int(uint32_t(desc)); float mask=attn_float(uint32_t(desc>>32));
        if (row<0 || mask==-INFINITY) continue;
        if (unsigned(row)>=nrows || !isfinite(mask)) {status=2;return;}
        load_kv: for (int i=0;i<64;++i) {
#pragma HLS PIPELINE II=1
            attn_word kw=keys[unsigned(row)*64+i], vw=values[unsigned(row)*64+i];
            for (int j=0;j<8;++j) {
#pragma HLS UNROLL
                k[i/8][(i%8)*8+j]=attn_half(attn_get(kw,j));
                v[i/8][(i%8)*8+j]=attn_half(attn_get(vw,j));
            }
        }
        // Sixteen partial sums per head preserve the CPU reduction order.
        kq_slots: for (int slot=0;slot<4*SOC_ATTN_Q_HEADS;++slot) {
#pragma HLS PIPELINE II=1
            int block=slot/SOC_ATTN_Q_HEADS,h=slot%SOC_ATTN_Q_HEADS;
            for (int j=0;j<16;++j) {
#pragma HLS UNROLL
                float prev=block?dot[h][j]:0.0f;
                dot[h][j]=attn_fma(k[h/4][block*16+j],q[h][block*16+j],prev);
            }
        }
        softmax_heads: for (int h=0;h<SOC_ATTN_Q_HEADS;++h) {
#pragma HLS PIPELINE II=1
            float t[4];
#pragma HLS ARRAY_PARTITION variable=t complete
            for(int j=0;j<4;++j) {
#pragma HLS UNROLL
                t[j]=(dot[h][j]+dot[h][j+8])+(dot[h][j+4]+dot[h][j+12]);
            }
            float score=((t[0]+t[1])+(t[2]+t[3]))*scale;
            score=score+mask;
            bool r=score>maxval[h];
            float old=maxval[h], next=r?score:old;
            float e=attn_exp(r?old-next:score-next);
            ms[h]=r?e:1.0f; vs[h]=r?1.0f:e; rescale[h]=r;
            sum[h]=attn_fma(sum[h],ms[h],vs[h]); maxval[h]=next;
        }
        // Each slot owns eight distinct accumulator elements. Adjacent slots
        // cannot read a value written by the preceding slot.
        value_slots: for(int slot=0;slot<8*SOC_ATTN_Q_HEADS;++slot) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=accum inter false
            int h=slot/8, base=slot*8;
            for(int j=0;j<8;++j) {
#pragma HLS UNROLL
                int d=slot%8*8+j;
                uint16_t old=accum[base+j];
                if(rescale[h]) old=attn_round_half(attn_half(old)*ms[h]);
                accum[base+j]=attn_round_half(attn_fma(v[h/4][d],vs[h],attn_half(old)));
            }
        }
    }
    float inverse[SOC_ATTN_Q_HEADS];
    for(int h=0;h<SOC_ATTN_Q_HEADS;++h) inverse[h]=sum[h]>0?1.0f/sum[h]:0.0f;
    write_attention: for(int i=0;i<SOC_ATTN_OUTPUT_ELEMENTS;++i) {
#pragma HLS PIPELINE II=1
        output[i]=attn_half(accum[i])*inverse[i/64];
    }
    status=0;
}
