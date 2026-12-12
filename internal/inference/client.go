package inference

import (
	"context"
	"errors"

	"github.com/lokeshMudhalvan/Max-AI/internal/requests"
	"github.com/lokeshMudhalvan/Max-AI/internal/workload"
)

var ErrInvalidClient = errors.New("invalid inference client")

type Client interface {
	// method to serve the request
	Serve(context.Context, requests.ClientOpts, string) (string, error)
	// method to stop the request
	Stop(*workload.InferenceJob) error
}

type ClientCreator interface {
	// Method to instantiate the required inference client
	CreateClient() Client
}

func GetInferenceClient(client string) (Client, error) {
	factory, ok := clients[client]
	if !ok {
		return nil, ErrInvalidEngine
	}
	return factory.CreateClient(), nil
}
