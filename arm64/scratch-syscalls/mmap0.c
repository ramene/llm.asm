#include <sys/mman.h>
#include <stdio.h>
#include <errno.h>
int main(){void*p=mmap(0,0,3,MAP_PRIVATE|MAP_ANON,-1,0);printf("libc mmap(len0 anon)=%p errno=%d\n",p,errno);}
