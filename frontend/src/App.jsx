import Predict from './Predict.jsx'
import TextBoxHome from './TextBoxHome.jsx'
import TextBoxAway from './TextBoxAway.jsx'



function App() {
  return (
    <div>
      <h1>Football Match Predictor</h1>

      <TextBoxHome/>
      <TextBoxAway/>

      <Predict/>
    </div>
  )
}

export default App