#include "../src/backend.hpp"
#include <iostream>
#include <chrono>
using namespace cpprove;
LucasPairResult reference(const Z& n, const Z& P, const Z& Q, unsigned k) {
  // Independent linear recurrence, no modular half or binary identities.
  Z prev=0, cur=1, vp=2, vc=P, q=1;
  if (!k) return {0,mod(Z(2),n),1};
  for(unsigned j=1;j<k;++j) {
    Z next=mod(P*cur-Q*prev,n), vn=mod(P*vc-Q*vp,n);
    prev=cur;cur=next;vp=vc;vc=vn;
  }
  for(unsigned j=0;j<k;++j) q=mod(q*Q,n);
  return {mod(cur,n),mod(vc,n),q};
}
int main(){
  unsigned checks=0;
  std::vector<Z> ns={3,5,9,15,65521,65535,65537,4294967295ULL};
  for(unsigned b:{31,32,33,63,64,65,127,128,129,511,512,513,8191,8192,8193}) ns.push_back((Z(1)<<b)-1);
  for(const Z& n:ns) {
    CudaMod gpu(n);
    for(auto pq: {std::pair<int,int>{1,-1},{1,2},{3,-5},{2,3},{0,0}}) {
      int P=pq.first,Q=pq.second; Z D=Z(P)*P-4*Q;
      for(unsigned k:{1u,3u,10u}) {
        auto base=reference(n,P,Q,k);
        for(unsigned e:{0u,1u,2u,3u,8u,17u,65u}) {
          auto got=gpu.lucas_pair_power(base.u,base.v,base.q,Z(e),D);
          auto want=reference(n,P,Q,k*e);
          if(got.u!=want.u || got.v!=want.v || got.q!=want.q){
            std::cerr<<"FAIL bits="<<bits(n)<<" P="<<P<<" Q="<<Q<<" k="<<k<<" e="<<e<<"\n";
            std::cerr<<"got "<<got.u<<","<<got.v<<","<<got.q<<" expected "<<want.u<<","<<want.v<<","<<want.q<<"\n";
            return 1;
          }
          if(mod(got.v*got.v-D*got.u*got.u-4*got.q,n)!=0) return 2;
          ++checks;
        }
      }
    }
    if(gpu.multiply(n-1,n-1)!=1 || gpu.power(Z(2),Z(17))!=boost::multiprecision::powm(Z(2),Z(17),n)) return 3;
    std::cout<<"bits="<<bits(n)<<" OK\n";
  }
  {
    Z n = (Z(1) << 357779) - 1;
    CudaMod gpu(n);
    for (auto pq : {std::pair<Z,Z>{1,2}, {n-3,n-2}}) {
      Z P=pq.first, Q=pq.second, D=P*P-4*Q;
      auto base=reference(n,P,Q,3);
      auto started=std::chrono::steady_clock::now();
      auto got=gpu.lucas_pair_power(base.u,base.v,base.q,Z(65),D);
      double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
      auto want=reference(n,P,Q,195);
      if (got.u!=want.u || got.v!=want.v || got.q!=want.q) {
        std::cerr<<"FAIL 357779-bit e=65\n"; return 4;
      }
      ++checks;
      std::cout<<"bits=357779 e=65 k=3 all-components OK seconds="<<elapsed<<"\n";
    }
  }
  std::cout<<"PASS "<<checks<<" all-component reference comparisons\n";
}
