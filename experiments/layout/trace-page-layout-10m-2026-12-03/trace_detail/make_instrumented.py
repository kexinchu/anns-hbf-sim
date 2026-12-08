from pathlib import Path
p=Path(__file__).resolve().parent
s=(p.parent/'engine.cpp').read_text()
s=s.replace('#include <cmath>','#include <cmath>\n#include <fstream>\n#include <iomanip>')
s=s.replace('U* answers,double* stats,U* traces,U tracecap,int threads){','U* answers,double* stats,U* traces,U tracecap,int threads,const char* logfile,int64_t skip){')
s=s.replace('std::unordered_set<U> seen,expanded,loaded;','std::ofstream log; if(logfile)log.open(logfile); log<<std::setprecision(9); U step=0;\n  std::unordered_set<U> seen,expanded,loaded;')
s=s.replace('if(!seen.insert(v).second)return;','if(isextra&&(skip==-2||int64_t(v)==skip)){if(log)log<<"K "<<step<<" "<<v<<"\\n";return;}\n   if(!seen.insert(v).second)return;')
s=s.replace('if(best.size()<L||p<best.top()){best.push(p);','bool admitted=best.size()<L||p<best.top();\n   if(log)log<<"S "<<step<<" "<<rounds<<" "<<v<<" "<<inv[v]/cap<<" "<<isextra<<" "<<admitted<<" "<<ip<<"\\n";\n   if(admitted){best.push(p);')
s=s.replace('if(!fresh.empty())++rounds;','if(!fresh.empty())++rounds;\n   if(log){for(U p:fresh)log<<"F "<<step<<" "<<rounds<<" "<<p<<"\\n";for(U v:required)log<<"D "<<step<<" "<<v<<" "<<inv[v]/cap<<"\\n";}')
s=s.replace('while(!frontier.empty()){\n   std::vector<U> parents;','while(!frontier.empty()){\n   ++step;\n   std::vector<U> parents;')
s=s.replace('parents.push_back(p.second);','parents.push_back(p.second);if(log)log<<"E "<<step<<" "<<rounds<<" "<<p.second<<"\\n";')
s=s.replace('if(w<n&&!seen.count(w))need.push_back(w);','if(w<n&&!seen.count(w)){need.push_back(w);if(log)log<<"N "<<step<<" "<<v<<" "<<w<<"\\n";}')
(p/'engine_trace.cpp').write_text(s)
