#include "sg3_read_service.hpp"
#include <iostream>
int main(int argc,char** argv) {
    std::ios::sync_with_stdio(false);
    return detailed_read_service(argc,argv,std::cin);
}
