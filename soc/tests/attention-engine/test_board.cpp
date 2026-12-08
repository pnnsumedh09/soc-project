#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
static void fill(ggml_tensor *t,int salt) {
    std::vector<float> f(ggml_nelements(t));
    for(size_t i=0;i<f.size();++i)f[i]=std::sin(float(i+salt)*.17f)*.6f;
    if(t->type==GGML_TYPE_F32)ggml_backend_tensor_set(t,f.data(),0,f.size()*4);
    else {std::vector<ggml_fp16_t> h(f.size());ggml_fp32_to_fp16_row(f.data(),h.data(),h.size());ggml_backend_tensor_set(t,h.data(),0,h.size()*2);}
}
int main(){
    setenv("SOC_GEMV","0",1);
    setenv("SOC_ATTN_FPGA","1",1);setenv("SOC_ATTN_FPGA_VERIFY","1",1);
    auto backend=ggml_backend_cpu_init();ggml_backend_cpu_set_n_threads(backend,1);
    for(int length:{31,256,513})for(int mapped:{0,1}){
        auto ctx=ggml_init({2*1024*1024,nullptr,true});
        auto q=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,64,1,16,1);
        auto ks=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,64,8,length);
        auto vs=ggml_new_tensor_3d(ctx,GGML_TYPE_F16,64,8,length);
        auto k=ggml_permute(ctx,ks,0,2,1,3),v=ggml_permute(ctx,vs,0,2,1,3);
        auto mask=ggml_new_tensor_2d(ctx,GGML_TYPE_F16,length,1);
        auto rows=mapped?ggml_new_tensor_1d(ctx,GGML_TYPE_I32,length):nullptr;
        auto y=rows?ggml_flash_attn_ext_rows(ctx,q,k,v,mask,rows,.125f,0,0):ggml_flash_attn_ext(ctx,q,k,v,mask,.125f,0,0);
        auto graph=ggml_new_graph(ctx);ggml_build_forward_expand(graph,y);
        auto new_row=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,512,1);
        auto index=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,1);
        auto vrows=ggml_view_2d(ctx,vs,512,length,1024,0);
        auto update=ggml_set_rows(ctx,vrows,new_row,index);
        auto update_graph=ggml_new_graph(ctx);ggml_build_forward_expand(update_graph,update);
        auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
        fill(q,1);fill(ks,7);fill(vs,11);fill(new_row,23);
        int64_t row_index=1;ggml_backend_tensor_set(index,&row_index,0,8);
        std::vector<ggml_fp16_t> masks(length,0);
        for(int i=0;i<length;++i)if(i%7==3)masks[i]=ggml_fp32_to_fp16(-INFINITY);
        ggml_backend_tensor_set(mask,masks.data(),0,masks.size()*2);
        if(rows){std::vector<int32_t> r(length);for(int i=0;i<length;++i)r[i]=i%13==0?-1:length-1-i;ggml_backend_tensor_set(rows,r.data(),0,r.size()*4);}
        for(int iteration=0;iteration<4;++iteration){
            if(iteration==1){ // cache row overwrite, no full-cache upload required
                if(ggml_backend_graph_compute(backend,update_graph)!=GGML_STATUS_SUCCESS)return 3;
            }
            if(iteration==2){fill(vs,17);fill(ks,19);} // restore/reset at same address
            if(iteration==3){std::fill(masks.begin(),masks.end(),ggml_fp32_to_fp16(-INFINITY));ggml_backend_tensor_set(mask,masks.data(),0,masks.size()*2);}
            if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)return 2;
        }
        ggml_backend_buffer_free(buffer);ggml_free(ctx);
    }
    ggml_backend_free(backend);
    puts("ATTENTION BOARD NUMERICAL AND CACHE TESTS PASS");
}
