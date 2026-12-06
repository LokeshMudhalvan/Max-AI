package gpu

// Represents a single GPU instance
type Instance interface {
	// Returns the GPU instance's UUID
	GetUUID() string
	// List the total memory capacity of the GPU instance
	TotalMemory() (uint64, error)
	// List the unused memory capacity of the GPU instance
	FreeMemory() (uint64, error)
	// List the used memory capacity of the GPU instance
	UsedMemory() (uint64, error)
}
