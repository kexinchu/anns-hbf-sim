#include "bank_adapter.hpp"
#include <iostream>
int main(){hbfsim::physical::hbm::HbmConfig c;c.refresh_enabled=true;BankAdapter b(c,8,[](auto,auto){},[](auto,auto,auto,auto){});std::cout<<"RED: synthetic bank adapter silently accepts refresh_enabled=true\n";}
