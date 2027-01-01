package app

import (
	"errors"
	"fmt"

	"nook/internal/config"
)

// ModelSwitch is what SwitchModelWithEffort switched to. EffortFallback
// reports that the session effort override was dropped because the new model
// does not take a reasoning effort; EffortState has the effort that applies.
type ModelSwitch struct {
	Provider, Model, API string
	EffortFallback       bool
}

// normalizeSessionEffort accepts the config's effort levels, or "" for the
// model's configured effort.
func normalizeSessionEffort(value string) (string, error) {
	effort, err := config.NormalizeEffort(value)
	if err != nil {
		return "", fmt.Errorf(`%w, or "" for the model default`, err)
	}
	return effort, nil
}

// checkModelEffort refuses an override for a model that neither is marked
// reasoning nor configures an effort, so a non-reasoning model never receives
// reasoning parameters.
func checkModelEffort(m config.Model, effort string) error {
	if effort != "" && !m.Reasoning && m.Effort == "" {
		return fmt.Errorf(`model %q does not take a reasoning effort (set "reasoning": true for it in the config)`, m.ID)
	}
	return nil
}

// SetSessionEffort overrides the current model's reasoning effort for the
// rest of this session without writing the config; "" restores the model's
// configured effort.
func (a *App) SetSessionEffort(value string) error {
	if a.Cfg == nil {
		return errors.New("no config loaded")
	}
	effort, err := normalizeSessionEffort(value)
	if err != nil {
		return err
	}
	if err := checkModelEffort(a.currentModel(), effort); err != nil {
		return err
	}
	a.Cfg.SetSessionEffort(effort)
	return nil
}

// EffortState returns the effective reasoning effort, the session override
// ("" when unset), and the current model's configured effort.
func (a *App) EffortState() (effort, session, modelDefault string) {
	modelDefault = a.currentModel().Effort
	if a.Cfg != nil {
		session = a.Cfg.SessionEffort()
	}
	effort = session
	if effort == "" {
		effort = modelDefault
	}
	return effort, session, modelDefault
}

// SwitchModelWithEffort is SwitchModel with the session effort settled in the
// same step. A non-nil effort sets the override, and the switch fails without
// changing anything when the new model cannot take it. A nil effort keeps the
// current override when the new model can take it and drops it otherwise.
func (a *App) SwitchModelWithEffort(provider, model string, effort *string) (ModelSwitch, error) {
	if a.Cfg == nil {
		return ModelSwitch{}, errors.New("no config loaded")
	}
	override := a.Cfg.SessionEffort()
	if effort != nil {
		var err error
		if override, err = normalizeSessionEffort(*effort); err != nil {
			return ModelSwitch{}, err
		}
	}
	fallback := false
	provName, modelID, api, err := a.switchModel(provider, model, func(m config.Model) error {
		if err := checkModelEffort(m, override); err != nil {
			if effort != nil {
				return err
			}
			override, fallback = "", true
		}
		return nil
	})
	if err != nil {
		return ModelSwitch{}, err
	}
	a.Cfg.SetSessionEffort(override)
	return ModelSwitch{Provider: provName, Model: modelID, API: api, EffortFallback: fallback}, nil
}
