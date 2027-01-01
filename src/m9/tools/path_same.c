/* path_same.c - tell whether two paths name the same existing file.
 * Used by gnck_convert to refuse writing its output over its input
 * through an alternate spelling (./INPUT.gnck, case variants) or a
 * hard link. Kept apart from the converter so the platform choice
 * stays out of the Power of Ten directive census. */
#include <stdio.h>

#ifdef _WIN32
#include <windows.h>

static int file_id(const char *path, BY_HANDLE_FILE_INFORMATION *out)
{
	HANDLE h = CreateFileA(path, 0,
			       FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
			       NULL, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, NULL);
	int ok;
	if(h == INVALID_HANDLE_VALUE) return 0;
	ok = GetFileInformationByHandle(h, out) ? 1 : 0;
	CloseHandle(h);
	return ok;
}

int gd_same_file(const char *a, const char *b)
{
	BY_HANDLE_FILE_INFORMATION ia, ib;
	if(!file_id(a, &ia) || !file_id(b, &ib)) return 0;
	return ia.dwVolumeSerialNumber == ib.dwVolumeSerialNumber
		&& ia.nFileIndexHigh == ib.nFileIndexHigh
		&& ia.nFileIndexLow == ib.nFileIndexLow;
}
#else
#include <sys/stat.h>

int gd_same_file(const char *a, const char *b)
{
	struct stat sa, sb;
	if(stat(a, &sa) != 0 || stat(b, &sb) != 0) return 0;
	return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
}
#endif
