import { SimulationResults } from '../simulation/experiment';

interface ScoreboardProps {
  results: SimulationResults | null;
  isSimulating: boolean;
}

export function ResultsScoreboard({ results, isSimulating }: ScoreboardProps) {
  if (isSimulating) {
    return (
      <div className="mt-8 flex flex-col items-center justify-center p-8 bg-gray-50 rounded-lg border border-gray-100 animate-pulse">
        <div className="h-8 w-8 rounded-full border-4 border-t-blue-600 border-gray-200 animate-spin mb-4"></div>
        <p className="text-gray-500 font-medium">Running Simulation...</p>
      </div>
    );
  }

  if (!results || results.finalStats.length === 0) {
    return (
      <div className="mt-8 flex flex-col items-center justify-center p-8 bg-gray-50 rounded-lg border border-dashed border-gray-300">
        <p className="text-gray-500 font-medium text-center">
          Configure agents and click 'Run Simulation' to see results here.
        </p>
      </div>
    );
  }

  const exportCsv = () => {
    let csvContent = "data:text/csv;charset=utf-8,";
    csvContent += "Agent,Final Average Reward,Optimal Action %,Cumulative Average Reward\n";
    
    results.finalStats.forEach(stat => {
        const row = [
            `"${stat.agentName}"`,
            stat.finalReward.toFixed(4),
            stat.optimalActionPercent.toFixed(2) + "%",
            stat.cumulativeAverageReward.toFixed(4)
        ].join(",");
        csvContent += row + "\n";
    });

    const encodedUri = encodeURI(csvContent);
    const link = document.createElement("a");
    link.setAttribute("href", encodedUri);
    link.setAttribute("download", "bandit_simulation_results.csv");
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  return (
    <div className="mt-8 space-y-4">
      <div className="flex justify-between items-center mb-4 border-b border-gray-100 pb-2">
        <h3 className="text-lg font-semibold text-gray-800">Final Results</h3>
        <button 
          onClick={exportCsv}
          className="text-xs px-3 py-1.5 bg-white border border-gray-200 hover:bg-gray-50 text-gray-700 rounded shadow-sm font-medium transition-colors focus:ring-2 focus:ring-blue-500 focus:outline-none"
        >
          Export CSV
        </button>
      </div>
      
      <div className="grid gap-3">
        {results.finalStats.map((stat) => (
          <div 
            key={stat.agentName} 
            className="p-3 bg-white rounded-lg border border-gray-100 shadow-sm flex flex-col"
            style={{ borderLeftWidth: '4px', borderLeftColor: stat.color }}
          >
            <h4 className="font-semibold text-sm text-gray-800 mb-2 truncate" title={stat.agentName}>
              {stat.agentName}
            </h4>
            
            <div className="grid grid-cols-3 gap-2 text-xs">
              <div className="flex flex-col">
                <span className="text-gray-500 mb-1">Final Reward</span>
                <span className="font-medium text-gray-900">{stat.finalReward.toFixed(3)}</span>
              </div>
              <div className="flex flex-col">
                <span className="text-gray-500 mb-1">Optimal Action</span>
                <span className="font-medium text-gray-900">{stat.optimalActionPercent.toFixed(1)}%</span>
              </div>
              <div className="flex flex-col">
                <span className="text-gray-500 mb-1">Cum. Reward</span>
                <span className="font-medium text-gray-900">{stat.cumulativeAverageReward.toFixed(3)}</span>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
