package app

import (
	"errors"
	"fmt"
	"slices"
	"strings"

	"nook/internal/config"
)

const setEffortRequiresEffortMessage = `set_effort requires effort (low|medium|high, or "" for model default)`

// ModelSwitchResult reports the effective generation effort after a switch.
type ModelSwitchResult struct {
	Provider           string `json:"provider"`
	Model              string `json:"model"`
	API                string `json:"api"`
	Effort             string `json:"effort"`
	EffortFallback     bool   `json:"effort_fallback"`
	ModelDefaultEffort string `json:"model_default_effort"`
}

func normalizeSessionEffort(value string) (string, error) {
	effort := strings.ToLower(strings.TrimSpace(value))
	switch effort {
	case "", "low", "medium", "high":
		return effort, nil
	default:
		return "", errors.New(setEffortRequiresEffortMessage)
	}
}

func validateModelEffort(model config.Model, effort string) error {
	if effort == "" {
		return nil
	}
	if !model.Reasoning {
		return fmt.Errorf("model %q does not support effort %q (available: none)", model.ID, effort)
	}
	if len(model.Efforts) > 0 && !slices.Contains(model.Efforts, effort) {
		return fmt.Errorf("model %q does not support effort %q (available: %s)", model.ID, effort, strings.Join(model.Efforts, ", "))
	}
	return nil
}

// SetSessionEffort sets a request-level override without writing the config.
func (a *App) SetSessionEffort(value string) (string, error) {
	effort, err := normalizeSessionEffort(value)
	if err != nil {
		return "", err
	}
	a.configMu.Lock()
	defer a.configMu.Unlock()
	if a.Cfg == nil {
		return "", fmt.Errorf("no config loaded")
	}
	if err := validateModelEffort(a.Model, effort); err != nil {
		return "", err
	}
	a.Cfg.SetSessionEffort(effort)
	if effort != "" {
		return effort, nil
	}
	return a.Model.Effort, nil
}

// EffortState returns effective effort, session override, and model default.
func (a *App) EffortState() (effort, sessionEffort, modelDefaultEffort string) {
	a.configMu.RLock()
	defer a.configMu.RUnlock()
	modelDefaultEffort = a.Model.Effort
	if a.Cfg != nil {
		sessionEffort = a.Cfg.SessionEffort()
	}
	effort = sessionEffort
	if effort == "" {
		effort = modelDefaultEffort
	}
	return effort, sessionEffort, modelDefaultEffort
}

func (a *App) modelForEffortSwitch(provider, model string) (config.Model, error) {
	cfg := a.Config
	searchOtherProviders := provider == "" && model != ""
	if provider == "" {
		provider = a.Provider
	}
	prov, ok := cfg.Select(provider)
	if !ok {
		return config.Model{}, fmt.Errorf("unknown provider %q (configured: %s)", provider, strings.Join(cfg.ProviderNames(), ", "))
	}
	provName := cfg.SelectedName(provider)
	if provName == "" {
		provName = provider
	}
	if model == "" && provName == cfg.DefaultProvider {
		model = cfg.DefaultModel
	}
	mdl, ok := prov.ResolveModel(model)
	if !ok && searchOtherProviders {
		if p, found := a.FindModel(model); found && p != provName {
			prov, _ = cfg.Select(p)
			provName = cfg.SelectedName(p)
			if provName == "" {
				provName = p
			}
			mdl, ok = prov.ResolveModel(model)
		}
	}
	if !ok {
		return config.Model{}, fmt.Errorf("unknown model %q for provider %q (models: %s)", model, provName, modelIDs(prov))
	}
	if mdl.ID == "" {
		return config.Model{}, fmt.Errorf("provider %q: no model configured (set \"model\" or add a \"models\" entry)", provName)
	}
	return mdl, nil
}

// SwitchModelWithEffort switches models and applies or preserves the session
// effort override. An omitted override falls back when the new model rejects it.
func (a *App) SwitchModelWithEffort(provider, model string, requestedEffort *string) (ModelSwitchResult, error) {
	a.configMu.Lock()
	defer a.configMu.Unlock()
	result := ModelSwitchResult{}
	if a.Config == nil || a.Cfg == nil {
		return result, fmt.Errorf("no config loaded")
	}
	mdl, err := a.modelForEffortSwitch(provider, model)
	if err != nil {
		return result, err
	}
	override := a.Cfg.SessionEffort()
	if requestedEffort != nil {
		effort, err := normalizeSessionEffort(*requestedEffort)
		if err != nil {
			return result, err
		}
		override = effort
	}
	if err := validateModelEffort(mdl, override); err != nil {
		if requestedEffort != nil {
			return result, err
		}
		override = ""
		result.EffortFallback = true
	}
	provName, modelID, apiMode, err := a.switchModel(provider, model)
	if err != nil {
		return ModelSwitchResult{}, err
	}
	a.Cfg.SetSessionEffort(override)
	result.Provider = provName
	result.Model = modelID
	result.API = apiMode
	result.Effort = override
	if result.Effort == "" {
		result.Effort = mdl.Effort
	}
	result.ModelDefaultEffort = mdl.Effort
	return result, nil
}
