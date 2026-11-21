package inference

import (
	"os"

	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
)

var engines = map[string]EngineCreator{
	"llamaCpp": LlamaCppEngineCreator{},
}

// Runs the inference jobs through various inference engines
type InferenceEngine interface {
	// Method to start inference
	Start(*workload.InferenceJob) error
	// Method to stop inference
	Stop()
	// Method to view the status/progress of inference
	Status()
	// Method to check if the engine is already running the model from a given model path
	IsModelRunning(string) bool
	// Method to stop the running model
	StopModel(string) error
}

type EngineCreator interface {
	// Method to instantiate the required inference engine
	CreateEngine() InferenceEngine
}

type ModelServer struct {
	process *os.Process
	host    string
	port    int
}

func NewModelServer(process *os.Process, host string, port int) ModelServer {
	return ModelServer{
		process: process,
		host:    host,
		port:    port,
	}
}

func GetInferenceEngine(engine string) InferenceEngine {
	factory := engines[engine]
	return factory.CreateEngine()
}
