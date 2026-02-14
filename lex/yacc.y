%{
#include <stdio.h>
#include <stdlib.h>
int yylex();
void yyerror(char *s) { printf("Error\n"); }
%}

%token NUMBER

%%

S : E '\n'   { printf("= %d\n", $1); }
  ;

E : E '+' E  { $$ = $1 + $3; }
  | E '-' E  { $$ = $1 - $3; }
  | E '*' E  { $$ = $1 * $3; }
  | E '/' E  { $$ = $1 / $3; }
  | '(' E ')' { $$ = $2; }
  | NUMBER    { $$ = $1; }
  ;

%%

int main() { return yyparse(); }
