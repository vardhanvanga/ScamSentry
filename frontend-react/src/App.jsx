import { Routes, Route, Navigate } from "react-router-dom"
import { useAuth } from "./context/AuthContext"
import WelcomePage from "./pages/WelcomePage"
import CustomerLogin from "./pages/CustomerLogin"
import EmployeeLogin from "./pages/EmployeeLogin"
import CustomerPortal from "./pages/CustomerPortal"
import EmployeeDashboard from "./pages/EmployeeDashboard"
import EmployeeAccounts from "./pages/EmployeeAccounts"
import EmployeeAbout from "./pages/EmployeeAbout"

function ProtectedRoute({ role, children }) {
  const { auth } = useAuth()
  if (auth.role !== role) return <Navigate to="/" replace />
  return children
}

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<WelcomePage />} />
      <Route path="/customer/login" element={<CustomerLogin />} />
      <Route path="/employee/login" element={<EmployeeLogin />} />
      <Route path="/customer/dashboard" element={
        <ProtectedRoute role="customer"><CustomerPortal /></ProtectedRoute>
      } />
      <Route path="/employee/dashboard" element={
        <ProtectedRoute role="employee"><EmployeeDashboard /></ProtectedRoute>
      } />
      <Route path="/employee/accounts" element={
        <ProtectedRoute role="employee"><EmployeeAccounts /></ProtectedRoute>
      } />
      <Route path="/employee/about" element={
        <ProtectedRoute role="employee"><EmployeeAbout /></ProtectedRoute>
      } />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  )
}
