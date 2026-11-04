// SPDX-License-Identifier: MIT
// Exercises the exact output writer with a large, already-computed record.
#include "../src/result_output.hpp"
#include <iostream>
#include <iterator>
int main(int argc,char**argv) {
  if(argc!=4)return 2;
  try {
    std::ifstream input(argv[1],std::ios::binary);
    std::string data((std::istreambuf_iterator<char>(input)),{});
    if(!input||data.empty())return 2;
    while(!data.empty()&&(data.back()=='\n'||data.back()=='\r'))data.pop_back();
    ResultOutput output(argv[2],argv[3],{argv[1]});
    output.save(data);
    std::cout<<"SAVED "<<data.size()<<" bytes\n";
    return 0;
  }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 2;}
}
