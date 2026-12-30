#include "sqlite3.h"
#include <stdio.h>
#include <string.h>
#include <windows.h>

#ifdef SQLITE_OS_OTHER
// This benchmark uses only :memory: databases. Reject all filesystem access.
static int reject_open(sqlite3_vfs* v, const char* path, sqlite3_file* f, int flags, int* out) {
    f->pMethods = NULL;
    return SQLITE_CANTOPEN;
}
static int random_bytes(sqlite3_vfs* v, int n, char* buf) {
    memset(buf, 0x57, n);
    return n;
}
int sqlite3_os_init(void) {
    static sqlite3_vfs memory_vfs = {
        .iVersion = 1, .szOsFile = sizeof(sqlite3_file), .mxPathname = 260,
        .zName = "memory_only", .xOpen = reject_open, .xRandomness = random_bytes
    };
    return sqlite3_vfs_register(&memory_vfs, 1);
}
int sqlite3_os_end(void) { return SQLITE_OK; }
#endif

int main(void) {
    sqlite3* db = NULL;
    sqlite3_stmt* stmt = NULL;
    LARGE_INTEGER begin, end, freq;
    if (sqlite3_open(":memory:", &db) != SQLITE_OK) return 1;
    const char* sql = "WITH RECURSIVE n(x) AS (VALUES(1) UNION ALL "
                      "SELECT x+1 FROM n WHERE x<10000) SELECT sum(x) FROM n";
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, NULL) != SQLITE_OK) return 2;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&begin);
    for (int i = 0; i < 100; ++i) {
        if (sqlite3_step(stmt) != SQLITE_ROW || sqlite3_column_int64(stmt, 0) != 50005000) return 3;
        if (sqlite3_reset(stmt) != SQLITE_OK) return 4;
    }
    QueryPerformanceCounter(&end);
    printf("100 x sum(1..10000) = 50005000, %.3f ms\n",
           (end.QuadPart - begin.QuadPart) * 1000.0 / freq.QuadPart);
    if (sqlite3_finalize(stmt) != SQLITE_OK) return 5;
    return sqlite3_close(db);
}
