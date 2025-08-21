import { ChilizAgent, type ChilizAgentConfig } from '../src/ChilizAgent.js';

export type ChilizAgentType = ChilizAgent;


export const createTestAgent = (config?: Partial<ChilizAgentConfig> & { personalityPrompt?: string }): ChilizAgent => {
  if (!config?.privateKey) {
    throw new Error('privateKey is required in config');
  }

  const defaultConfig: ChilizAgentConfig = {
    privateKey: config.privateKey,
    rpcUrl: config?.rpcUrl || 'https://spicy-rpc.chiliz.com/',
    model: config?.model || 'gpt-4o-mini',
    openAiApiKey: config?.openAiApiKey,
    anthropicApiKey: config?.anthropicApiKey,
    personalityPrompt: config?.personalityPrompt,
  };

  return new ChilizAgent(defaultConfig);
};


