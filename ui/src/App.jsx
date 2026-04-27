import React, { useState, useEffect, useRef } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import { Play, Square, Activity, Droplet, Utensils, MessageSquare } from 'lucide-react';
import axios from 'axios';

// Fast API backend URL
const API_BASE = 'http://localhost:8000/api';

export default function App() {
  const wsRef = useRef(null);
  const chatEndRef = useRef(null);  // For auto-scrolling to bottom of chat
  const [patients, setPatients] = useState([]);
  const [selectedPatient, setSelectedPatient] = useState('adolescent#001');
  const [isRunning, setIsRunning] = useState(false);
  const [metrics, setMetrics] = useState([]);
  
  // Real-time stat readouts
  const [currentBg, setCurrentBg] = useState(120);
  const [currentIob, setCurrentIob] = useState(0);
  const [currentBasal, setCurrentBasal] = useState(0);

  // Meal & Chat interactions
  const [mealCarbs, setMealCarbs] = useState(45);
  const [chatMessage, setChatMessage] = useState('');
  const [chatLog, setChatLog] = useState([]);

  // Auto-scroll to bottom of chat when new messages arrive
  useEffect(() => {
    if (chatEndRef.current) {
      chatEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [chatLog]);

  // Load patient list on mount
  useEffect(() => {
    axios.get(`${API_BASE}/patients`).then(res => {
      setPatients(res.data.patients || []);
    }).catch(err => console.error(err));
  }, []);

  // Connect to websocket when running
  useEffect(() => {
    if (isRunning) {
      wsRef.current = new WebSocket('ws://localhost:8000/ws');
      wsRef.current.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === 'SIM_STEP') {
          const d = msg.data;
          // Ensure valid numbers
          setMetrics(prev => {
            const newHistory = [...prev, { time: d.step * 5, bg: d.bg, iob: d.iob, insulin: d.basal }];
            if (newHistory.length > 50) newHistory.shift();
            return newHistory;
          });
          setCurrentBg(Math.round(d.bg));
          setCurrentIob(d.iob.toFixed(2));
          setCurrentBasal(d.basal.toFixed(2));
        } else if (msg.type === 'SIM_RESET') {
          setMetrics([]);
        } else if (msg.type === 'CHAT_ECHO') {
          setChatLog(prev => [...prev, { sender: 'System', text: 'Acknowledged: ' + msg.message }]);
        } else if (msg.type === 'DAILY_MEAL_SUGGESTION') {
          setChatLog(prev => [...prev, { sender: 'AI Assistant', text: '📋 Daily Meal Suggestion:\n\n' + msg.message }]);
        } else if (msg.type === 'LLM_RECOMMENDATION') {
          setChatLog(prev => [...prev, { sender: 'AI Assistant', text: msg.message }]);
        }
      };
      wsRef.current.onerror = () => {
        setChatLog(prev => [...prev, { sender: 'System', text: 'WebSocket connection error.' }]);
      };
    }
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, [isRunning]);

  const toggleSimulation = async () => {
    if (!isRunning) {
      setMetrics([]);
      await axios.post(`${API_BASE}/start`, { patient_name: selectedPatient });
      setIsRunning(true);
    } else {
      await axios.post(`${API_BASE}/stop`);
      setIsRunning(false);
    }
  };

  const handleInjectMeal = async () => {
    if (!isRunning) return alert("Start the simulation first!");
    await axios.post(`${API_BASE}/inject_meal`, { cho_grams: mealCarbs, gi_score: 0.6 });
    setChatLog(prev => [...prev, { sender: 'System', text: `Injected unannounced meal: ${mealCarbs}g CHO` }]);
  };

  const handleGetMealSuggestion = async () => {
    if (!isRunning) return alert("Start the simulation first!");
    try {
      const res = await axios.post(`${API_BASE}/daily_meal_suggestion`);
      // Note: The suggestion is also broadcast via websocket and handled in onmessage
      // So we don't add it here to avoid duplicate messages
      if (res.data.status !== 'success') {
        setChatLog(prev => [...prev, { sender: 'System', text: res.data.message || 'Failed to get meal suggestion' }]);
      }
    } catch (err) {
      setChatLog(prev => [...prev, { sender: 'System', text: 'Error getting meal suggestion' }]);
    }
  };

  const handleSendChat = () => {
    const message = chatMessage.trim();
    if (!message) return;
    setChatLog(prev => [...prev, { sender: 'User', text: message }]);

    if (!isRunning) {
      setChatLog(prev => [...prev, { sender: 'System', text: 'Start simulation first to send announcements.' }]);
      setChatMessage('');
      return;
    }

    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      setChatLog(prev => [...prev, { sender: 'System', text: 'WebSocket is not connected yet. Please retry.' }]);
      setChatMessage('');
      return;
    }

    wsRef.current.send(message);
    setChatMessage('');
  };

  return (
    <div className="min-h-screen bg-gray-50 flex flex-col p-4 md:p-8 font-sans">
      
      {/* Header */}
      <header className="flex flex-col md:flex-row justify-between items-center mb-6 bg-white p-4 rounded-xl shadow-sm border border-gray-100">
        <div className="flex items-center space-x-3 mb-4 md:mb-0">
          <Activity className="text-blue-600 w-8 h-8" />
          <h1 className="text-2xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-blue-700 to-indigo-700">
            RL System Dashboard
          </h1>
        </div>
        
        <div className="flex items-center space-x-4">
          <select 
            className="px-4 py-2 border border-gray-200 rounded-lg bg-gray-50 text-gray-700 focus:outline-none focus:ring-2 focus:ring-blue-500"
            value={selectedPatient}
            onChange={(e) => setSelectedPatient(e.target.value)}
            disabled={isRunning}
          >
            {patients.map(p => <option key={p} value={p}>{p}</option>)}
          </select>

          <button 
            onClick={toggleSimulation}
            className={`flex items-center px-6 py-2 rounded-lg font-semibold text-white transition-all shadow-md ${
              isRunning ? 'bg-red-500 hover:bg-red-600' : 'bg-green-500 hover:bg-green-600'
            }`}
          >
            {isRunning ? <><Square className="w-4 h-4 mr-2" fill="currentColor"/> Stop Sim</> : 
                         <><Play className="w-4 h-4 mr-2" fill="currentColor"/> Start Sim (1s=5m)</>}
          </button>
        </div>
      </header>

      {/* Main Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 flex-1">
        
        {/* Left Column (Charts & Stats) */}
        <div className="lg:col-span-2 space-y-6 flex flex-col">
          
          {/* Quick Stats Cards */}
          <div className="grid grid-cols-3 gap-4">
            <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-100 flex items-center justify-between">
              <div>
                <p className="text-sm text-gray-500 font-medium">Current BG</p>
                <p className={`text-3xl font-bold ${currentBg < 70 ? 'text-red-500' : currentBg > 180 ? 'text-orange-500' : 'text-green-600'}`}>
                  {currentBg} <span className="text-lg font-normal text-gray-400">mg/dL</span>
                </p>
              </div>
              <Activity className="w-10 h-10 text-gray-200" />
            </div>
            
            <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-100 flex items-center justify-between">
              <div>
                <p className="text-sm text-gray-500 font-medium">Active IOB</p>
                <p className="text-3xl font-bold text-blue-600">
                  {currentIob} <span className="text-lg font-normal text-gray-400">U</span>
                </p>
              </div>
              <Droplet className="w-10 h-10 text-blue-100" />
            </div>

            <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-100 flex items-center justify-between">
              <div>
                <p className="text-sm text-gray-500 font-medium">Basal Rate</p>
                <p className="text-3xl font-bold text-indigo-600">
                  {currentBasal} <span className="text-lg font-normal text-gray-400">U/hr</span>
                </p>
              </div>
              <Droplet className="w-10 h-10 text-indigo-100" />
            </div>
          </div>

          {/* Main Chart */}
          <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-100 flex-1 min-h-[400px]">
            <h3 className="text-lg font-semibold text-gray-800 mb-4 tracking-tight">Blood Glucose Trajectory</h3>
            <ResponsiveContainer width="100%" height="85%">
              <LineChart data={metrics}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} stroke="#E5E7EB"/>
                <XAxis dataKey="time" type="number" domain={['dataMin', 'dataMax']} tickFormatter={(m) => `${m}m`} stroke="#9CA3AF" />
                <YAxis domain={[40, 300]} stroke="#9CA3AF" />
                <Tooltip />
                <Legend />
                <Line type="monotone" dataKey="bg" stroke="#2563EB" strokeWidth={3} dot={false} name="Blood Glucose (mg/dL)" isAnimationActive={false} />
                <Line type="monotone" dataKey="insulin" stroke="#8B5CF6" strokeWidth={2} dot={false} name="Insulin (U/hr)" yAxisId="right" isAnimationActive={false} />
                <YAxis yAxisId="right" orientation="right" domain={[0, 6]} stroke="#8B5CF6" />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Right Column (Controls & Chat) */}
        <div className="space-y-6 flex flex-col">
          
          {/* Ground Truth Injector (User actually eating) */}
          <div className="bg-white p-6 rounded-xl shadow-sm border border-gray-100">
            <h3 className="text-lg font-semibold text-gray-800 mb-4 tracking-tight flex items-center">
              <Utensils className="w-5 h-5 mr-2 text-orange-500" />
              Physical Interventions
            </h3>
            <p className="text-sm text-gray-500 mb-4">Simulate the patient physically consuming carbohydrates (unannounced).</p>
            <div className="flex flex-col space-y-2">
              <div className="flex items-center space-x-2">
                <input
                  type="number"
                  className="flex-1 min-w-0 px-4 py-2 border border-gray-200 rounded-lg focus:outline-none focus:border-blue-500 text-gray-800"
                  value={mealCarbs}
                  onChange={e => setMealCarbs(Number(e.target.value))}
                  min="0"
                  max="150"
                />
                <span className="text-gray-400 text-sm whitespace-nowrap">grams</span>
              </div>
              <div className="flex space-x-2">
                <button
                  onClick={handleInjectMeal}
                  className="flex-1 px-4 py-2 bg-orange-500 text-white font-medium rounded-lg hover:bg-orange-600 transition-colors"
                >
                  Eat Now
                </button>
                <button
                  onClick={handleGetMealSuggestion}
                  className="flex-1 px-4 py-2 bg-green-500 text-white font-medium rounded-lg hover:bg-green-600 transition-colors"
                  title="Get personalized meal suggestions based on your glucose trends"
                >
                  Get Meal Plan
                </button>
              </div>
            </div>
          </div>

          {/* User LLM Chat Interface */}
          <div className="bg-white p-0 rounded-xl shadow-sm border border-gray-100 flex flex-col overflow-hidden h-[400px]">
             <div className="p-4 bg-gray-50 border-b border-gray-100 flex items-center">
                <MessageSquare className="w-5 h-5 mr-2 text-indigo-500" />
                <h3 className="text-lg font-semibold text-gray-800 tracking-tight">Hybrid AI Assistant</h3>
             </div>
             
             {/* Chat Messages */}
             <div className="flex-1 p-4 overflow-y-auto bg-white space-y-4">
               {chatLog.length === 0 ? (
                 <div className="h-full flex items-center justify-center text-gray-400 text-sm text-center">
                   No messages yet.<br/>Try saying: "I am going to eat 40g of carbs in 15 minutes."
                 </div>
               ) : (
                 chatLog.map((msg, idx) => (
                   <div key={idx} className={`flex flex-col ${msg.sender === 'User' ? 'items-end' : 'items-start'}`}>
                     <span className={`px-4 py-2 rounded-2xl max-w-[85%] text-sm shadow-sm ${
                       msg.sender === 'User' ? 'bg-blue-600 text-white rounded-br-none' : 'bg-gray-100 text-gray-800 rounded-bl-none'
                     }`}>
                       {msg.text}
                     </span>
                     <span className="text-[10px] text-gray-400 mt-1 mx-1">{msg.sender}</span>
                   </div>
                 ))
               )}
               <div ref={chatEndRef} />
             </div>

             {/* Chat Input */}
             <div className="p-3 bg-white border-t border-gray-100 flex items-center space-x-2">
               <input 
                type="text" 
                autoComplete="off"
                placeholder="Announce a meal or exercise..."
                className="flex-1 px-4 py-2 border border-gray-200 rounded-full focus:outline-none focus:border-indigo-500 text-sm"
                value={chatMessage}
                onChange={(e) => setChatMessage(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && handleSendChat()}
               />
               <button 
                 onClick={handleSendChat}
                 className="p-2 bg-indigo-600 rounded-full text-white hover:bg-indigo-700 transition-colors shadow-sm"
               >
                 <Play className="w-4 h-4 ml-0.5" fill="currentColor"/>
               </button>
             </div>
          </div>

        </div>
      </div>
    </div>
  );
}
