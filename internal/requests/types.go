package requests

// TODO: Improve the struct attributes. This is just a quick a prototype
type InferenceRequest struct {
	// The path to model to use for inference
	Model string
	// Optional: Number of layers to be loaded on to the GPU. By default all layers are loaded onto the GPU
	GPULayers int
	// Optional: To customize context length for the inference job
	Context int
}
