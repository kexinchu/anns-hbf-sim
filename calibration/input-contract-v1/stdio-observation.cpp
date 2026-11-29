#include <iostream>
#include <cstdio>
#include <string>
int main(){std::string x;while(std::cin>>x){} std::cerr<<std::cin.bad()<<' '<<std::cin.eof()<<' '<<std::ferror(stdin)<<'\n';}
