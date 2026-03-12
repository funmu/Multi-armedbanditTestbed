import { useState } from 'react';
import { AgentConfig } from '../simulation/experiment';
import { PlusCircle, X, Shuffle, AlertCircle } from 'lucide-react';

interface ControlPanelProps {
  onRunSimulation: (
    kArms: number, 
    numSteps: number, 
    numRuns: number, 
    agents: AgentConfig[]
  ) => void;
  isSimulating: boolean;
  onClear: () => void;
}

const DEFAULT_COLORS = [
  '#2563EB', '#DC2626', '#16A34A', '#D97706', '#9333EA', '#0891B2', '#BE185D'
];

export function ControlPanel({ onRunSimulation, isSimulating, onClear }: ControlPanelProps) {
  const [kArms, setKArms] = useState<number>(10);
  const [numSteps, setNumSteps] = useState<number>(1000);
  const [numRuns, setNumRuns] = useState<number>(1000);

  const [agents, setAgents] = useState<AgentConfig[]>([
    { id: '1', type: 'greedy', name: 'Greedy', color: DEFAULT_COLORS[0] },
    { id: '2', type: 'epsilon_greedy', name: 'Epsilon = 0.01', epsilon: 0.01, color: DEFAULT_COLORS[1] },
    { id: '3', type: 'epsilon_greedy', name: 'Epsilon = 0.1', epsilon: 0.1, color: DEFAULT_COLORS[2] },
    { id: '4', type: 'optimistic', name: 'Optimistic (Q=5)', initialValue: 5.0, color: DEFAULT_COLORS[3] },
    { id: '5', type: 'ucb', name: 'UCB (c=2)', c: 2.0, color: DEFAULT_COLORS[4] },
  ]);

  const [newAgentType, setNewAgentType] = useState<string>('epsilon_greedy');
  const [error, setError] = useState<string | null>(null);

  const handleAddAgent = () => {
    if (agents.length >= 7) {
      setError("Maximum 7 agents supported for visual clarity.");
      return;
    }
    
    setError(null);
    const id = Date.now().toString();
    const color = DEFAULT_COLORS[agents.length % DEFAULT_COLORS.length];
    
    const baseConfig: AgentConfig = { id, type: newAgentType, name: '', color };
    
    switch (newAgentType) {
      case 'greedy': baseConfig.name = `Greedy ${id.slice(-3)}`; break;
      case 'epsilon_greedy': baseConfig.name = `Eps=0.1`; baseConfig.epsilon = 0.1; break;
      case 'optimistic': baseConfig.name = `Opt (Q=5)`; baseConfig.initialValue = 5.0; break;
      case 'ucb': baseConfig.name = `UCB (c=2)`; baseConfig.c = 2.0; break;
      case 'gradient': baseConfig.name = `Gradient (a=0.1)`; baseConfig.alpha = 0.1; break;
    }
    setAgents([...agents, baseConfig]);
  };

  const removeAgent = (id: string) => { setAgents(agents.filter(a => a.id !== id)); setError(null); };
  const updateAgent = (id: string, updates: Partial<AgentConfig>) => { setAgents(agents.map(a => a.id === id ? { ...a, ...updates } : a)); };

  const handleRun = () => {
    if (agents.length === 0) {
      setError("Add at least one agent to run simulation.");
      return;
    }
    setError(null);
    onRunSimulation(kArms, numSteps, numRuns, agents);
  };

  return (
    <div className="flex flex-col h-full bg-white px-5 py-6">
      <div className="mb-6">
        <h2 className="text-xl font-bold text-gray-900 mb-1">Bandit Testbed</h2>
        <p className="text-xs text-gray-500">Configure parameters and agents</p>
      </div>

      <div className="space-y-4 mb-6">
        <h3 className="text-xs font-bold text-gray-700 uppercase tracking-wider mb-2 pb-1 border-b border-gray-100">Environment</h3>
        <div className="grid grid-cols-2 gap-3">
          <div className="flex flex-col space-y-1">
            <label className="text-xs font-semibold text-gray-600">Num Arms (k)</label>
            <input type="number" min={2} max={100} value={kArms} onChange={e => setKArms(Number(e.target.value))} className="px-2 py-1.5 bg-gray-50 border border-gray-200 rounded text-sm focus:outline-none focus:ring-1 focus:ring-blue-500" />
          </div>
          <div className="flex flex-col space-y-1">
            <label className="text-xs font-semibold text-gray-600">Steps</label>
            <input type="number" min={10} max={10000} value={numSteps} onChange={e => setNumSteps(Number(e.target.value))} className="px-2 py-1.5 bg-gray-50 border border-gray-200 rounded text-sm focus:outline-none focus:ring-1 focus:ring-blue-500" />
          </div>
          <div className="flex flex-col space-y-1 col-span-2">
            <label className="text-xs font-semibold text-gray-600">Runs (Averaging)</label>
            <input type="number" min={1} max={5000} value={numRuns} onChange={e => setNumRuns(Number(e.target.value))} className="px-2 py-1.5 bg-gray-50 border border-gray-200 rounded text-sm focus:outline-none focus:ring-1 focus:ring-blue-500" />
          </div>
        </div>
      </div>

      <div className="space-y-3 mb-6 flex-grow overflow-y-auto pr-1">
        <div className="flex justify-between items-center mb-1 pb-1 border-b border-gray-100">
          <h3 className="text-xs font-bold text-gray-700 uppercase tracking-wider">Agents</h3>
          <span className="text-[10px] bg-blue-100 text-blue-800 font-bold px-1.5 py-0.5 rounded-full">{agents.length} / 7</span>
        </div>

        <div className="space-y-2">
          {agents.map((agent) => (
            <div key={agent.id} className="p-2.5 bg-gray-50 rounded-md border border-gray-200 shadow-sm relative group">
              <button onClick={() => removeAgent(agent.id)} className="absolute -top-1.5 -right-1.5 bg-white text-gray-400 hover:text-red-500 rounded-full border border-gray-200 shadow-sm p-0.5 z-10 opacity-0 group-hover:opacity-100"><X size={12} /></button>
              <div className="flex items-center space-x-2 mb-1.5">
                <input type="color" value={agent.color} onChange={e => updateAgent(agent.id, { color: e.target.value })} className="w-5 h-5 rounded cursor-pointer border-0 p-0 flex-shrink-0" />
                <input type="text" value={agent.name} onChange={e => updateAgent(agent.id, { name: e.target.value })} className="flex-grow bg-transparent border-b border-gray-300 focus:border-blue-500 focus:outline-none px-1 py-0.5 text-sm font-semibold text-gray-800 truncate" />
              </div>
              
              {agent.type === 'epsilon_greedy' && (
                <div className="flex items-center space-x-2 pl-7"><label className="text-[11px] text-gray-500 font-medium">Epsilon (ε):</label><input type="number" step="0.01" min="0" max="1" value={agent.epsilon} onChange={e => updateAgent(agent.id, { epsilon: Number(e.target.value) })} className="w-16 px-1.5 py-0.5 bg-white border border-gray-200 rounded text-xs focus:outline-none focus:ring-1" /></div>
              )}
              {agent.type === 'optimistic' && (
                <div className="flex items-center space-x-2 pl-7"><label className="text-[11px] text-gray-500 font-medium">Initial Q:</label><input type="number" step="0.5" value={agent.initialValue} onChange={e => updateAgent(agent.id, { initialValue: Number(e.target.value) })} className="w-16 px-1.5 py-0.5 bg-white border border-gray-200 rounded text-xs focus:outline-none focus:ring-1" /></div>
              )}
              {agent.type === 'ucb' && (
                <div className="flex items-center space-x-2 pl-7"><label className="text-[11px] text-gray-500 font-medium">Conf (c):</label><input type="number" step="0.1" value={agent.c} onChange={e => updateAgent(agent.id, { c: Number(e.target.value) })} className="w-16 px-1.5 py-0.5 bg-white border border-gray-200 rounded text-xs focus:outline-none focus:ring-1" /></div>
              )}
              {agent.type === 'gradient' && (
                <div className="flex items-center space-x-2 pl-7"><label className="text-[11px] text-gray-500 font-medium">Step (α):</label><input type="number" step="0.05" value={agent.alpha} onChange={e => updateAgent(agent.id, { alpha: Number(e.target.value) })} className="w-16 px-1.5 py-0.5 bg-white border border-gray-200 rounded text-xs focus:outline-none focus:ring-1" /></div>
              )}
            </div>
          ))}
        </div>

        <div className="flex items-center space-x-2 mt-3 text-sm">
          <select value={newAgentType} onChange={e => setNewAgentType(e.target.value)} className="flex-grow px-2 py-1.5 bg-gray-50 border border-gray-200 rounded focus:outline-none focus:ring-1 focus:ring-blue-500 text-gray-700">
            <option value="greedy">Greedy</option>
            <option value="epsilon_greedy">Epsilon-Greedy</option>
            <option value="optimistic">Optimistic Init</option>
            <option value="ucb">UCB</option>
            <option value="gradient">Gradient</option>
          </select>
          <button onClick={handleAddAgent} disabled={agents.length >= 7 || isSimulating} className="p-1.5 bg-blue-50 text-blue-600 hover:bg-blue-100 rounded border border-blue-200 disabled:opacity-50"><PlusCircle size={18} /></button>
        </div>
      </div>

      {error && (
        <div className="mb-3 p-2 bg-red-50 text-red-700 text-xs rounded flex items-start space-x-1.5 border border-red-100">
          <AlertCircle size={14} className="mt-0.5 flex-shrink-0" /><span>{error}</span>
        </div>
      )}

      <div className="flex space-x-2 mt-auto pt-4 border-t border-gray-100">
        <button onClick={onClear} disabled={isSimulating || agents.length === 0} className="flex-1 py-2 px-3 bg-white border border-gray-300 text-gray-700 font-semibold rounded hover:bg-gray-50 focus:outline-none disabled:opacity-50 text-sm flex items-center justify-center space-x-1.5 transition-colors">
          <Shuffle size={14} /><span>Clear</span>
        </button>
        <button onClick={handleRun} disabled={isSimulating} className="flex-[2] py-2 px-3 bg-blue-600 border border-blue-700 text-white font-bold rounded hover:bg-blue-700 focus:outline-none disabled:opacity-70 text-sm shadow-sm flex items-center justify-center space-x-1.5 transition-colors">
          {isSimulating ? <><div className="w-4 h-4 border-2 border-white border-t-transparent rounded-full animate-spin"></div><span>Running...</span></> : <span>Run Simulation</span>}
        </button>
      </div>
    </div>
  );
}
