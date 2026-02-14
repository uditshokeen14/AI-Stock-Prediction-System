%{
#include <stdio.h>
%}
%%
[0-9]+\.[0-9]+ { printf("%s is a Float\n", yytext); } 
[0-9]+ { printf("%s is an Integer\n", yytext); }
.|\n { printf("%s is Invalid\n", yytext); }
%%
int main() { 
yylex(); 
return 0;
}
int yywrap() { 
return 1;
}