export default function Footer() {
  return (
    <footer className="w-full border-t border-neutral-200 bg-white mt-auto">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-4 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-neutral-500">
        <span>© 2026 Vardhan Vanga — ScamSentry STAR-Fraud Engine</span>
        <div className="flex items-center gap-4">
          <a href="#privacy" onClick={(e) => e.preventDefault()} className="hover:text-black transition-colors">
            Privacy Policy
          </a>
          <a href="#terms" onClick={(e) => e.preventDefault()} className="hover:text-black transition-colors">
            Terms of Service
          </a>
          <a href="#contact" onClick={(e) => e.preventDefault()} className="hover:text-black transition-colors">
            Compliance Desk
          </a>
        </div>
      </div>
    </footer>
  )
}
