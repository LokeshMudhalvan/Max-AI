package inference

import (
	"errors"
	"log/slog"
)

var (
	engines                = map[string]EngineCreator{}
	clients                = map[string]ClientCreator{}
	ErrEmptyEngineCreator  = errors.New("passed an empty engine creator")
	ErrEngineCreatorExists = errors.New("engine creator exists for the engine already")
	ErrEmptyClientCreator  = errors.New("passed an empty client creator")
	ErrClientCreatorExists = errors.New("client creator exists for the client already")
)

func RegisterEngines(engine string, creator EngineCreator) error {
	if creator == nil {
		return ErrEmptyEngineCreator
	}
	if _, ok := engines[engine]; ok {
		slog.Error("engine creator exists for the engine already.", "engine", engine)
		return ErrEngineCreatorExists
	}

	engines[engine] = creator
	return nil
}

func RegisterClients(client string, creator ClientCreator) error {
	if creator == nil {
		return ErrEmptyClientCreator
	}
	if _, ok := clients[client]; ok {
		slog.Error("client creator exists for the engine already.", "client", client)
		return ErrClientCreatorExists
	}

	clients[client] = creator
	return nil
}
