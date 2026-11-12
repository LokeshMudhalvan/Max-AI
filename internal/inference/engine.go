package inference

// Runs the inference jobs through various inference engines
type InferenceEngine interface {
	// Method to start inference
	Start()
	// Method to stop inference
	Stop()
	// Method to view the status/progress of inference
	Status()
}
