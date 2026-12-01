package helpers

import (
	"errors"
	"os"
	"strings"
)

func FileExists(path string) (bool, error) {
	if _, err := os.Stat(path); err == nil {
		return true, nil
	} else if errors.Is(err, os.ErrNotExist) {
		return false, nil
	} else {
		return false, err
	}
}

func GetFileName(path string) string {
	path = strings.TrimRight(path, "/")
	splitPath := strings.Split(path, "/")
	file := splitPath[len(splitPath)-1]
	return file
}
