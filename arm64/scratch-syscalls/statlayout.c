#include <sys/stat.h>
#include <stdio.h>
#include <stddef.h>
#include <time.h>
int main(){printf("sizeof=%zu st_size@%zu CLOCK_MONOTONIC=%d UPTIME_RAW=%d\n",sizeof(struct stat),offsetof(struct stat,st_size),CLOCK_MONOTONIC,CLOCK_UPTIME_RAW);}
