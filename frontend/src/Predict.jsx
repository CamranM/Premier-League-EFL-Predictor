import { useState } from 'react';

function Predict(){
    const [prediction, setPrediction] = useState(null);

    async function handleClick() {
        console.log("Clicked");
        
        const homeTeam = document.getElementById("homeTeam").value;
        const awayTeam = document.getElementById("awayTeam").value;
        const url = `http://localhost:8000/predict?home_team=${encodeURIComponent(homeTeam)}&away_team=${encodeURIComponent(awayTeam)}`;
        const response = await fetch(url);
        const data = await response.json();
        setPrediction(data);
    }


    return (
        <div>
            <button onClick={handleClick}>Predict</button>
            {prediction && (
            <div>
                <p>Home win: {prediction.home_win}</p>
                <p>Draw: {prediction.draw}</p>
                <p>Away win: {prediction.away_win}</p>
            </div>
        )}
        </div>
        
    );
}
export default Predict