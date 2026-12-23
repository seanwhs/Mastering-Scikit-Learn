import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { BookOpen, FlaskConical, Gamepad2, GraduationCap, Home, Library, Search, UploadCloud } from "lucide-react";
import { Button } from "@/components/ui/button";
import SearchDialog from "@/components/SearchDialog";
import { cn } from "@/lib/utils";

const NAV = [
  { to: "/", label: "Home", icon: Home },
  { to: "/library", label: "Learning Hub", icon: Library },
  { to: "/book/main-book", label: "Main Book", icon: BookOpen },
  { to: "/tutorials", label: "Tutorials", icon: GraduationCap },
  { to: "/game", label: "3D Game", icon: Gamepad2 },
  { to: "/uploader", label: "Uploader", icon: UploadCloud },
];

export default function Layout() {
  const [searchOpen, setSearchOpen] = useState(false);
  const location = useLocation();

  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setSearchOpen(true);
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, []);

  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [location.pathname]);

  return (
    <div className="flex min-h-screen flex-col">
      <header className="sticky top-0 z-40 border-b border-border bg-card/90 backdrop-blur supports-[backdrop-filter]:bg-card/75">
        <div className="mx-auto flex h-14 max-w-7xl items-center gap-3 px-4">
          <Link to="/" className="flex items-center gap-2 font-bold tracking-tight">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary text-primary-foreground">
              <FlaskConical className="h-4.5 w-4.5" />
            </span>
            <span className="hidden sm:inline">Mastering Scikit-Learn</span>
            <span className="sm:hidden">MSL</span>
            <span className="hidden rounded-full border border-amber-300 bg-amber-50 px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-amber-700 md:inline">
              Draft Edition
            </span>
          </Link>

          <nav className="ml-4 hidden flex-1 items-center gap-1 lg:flex">
            {NAV.map((item) => (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === "/"}
                className={({ isActive }) =>
                  cn(
                    "flex items-center gap-1.5 rounded-md px-3 py-1.5 text-sm font-medium transition-colors",
                    isActive
                      ? "bg-teal-50 text-teal-800"
                      : "text-slate-600 hover:bg-muted2 hover:text-foreground"
                  )
                }
              >
                <item.icon className="h-3.5 w-3.5" />
                {item.label}
              </NavLink>
            ))}
          </nav>

          <div className="ml-auto flex items-center gap-2">
            <Button variant="outline" size="sm" onClick={() => setSearchOpen(true)}>
              <Search className="h-4 w-4" />
              <span className="hidden sm:inline">Search</span>
              <kbd className="ml-1 hidden rounded border border-border bg-muted2 px-1.5 text-[10px] text-muted md:inline">
                Ctrl K
              </kbd>
            </Button>
          </div>
        </div>

        {/* mobile nav */}
        <nav className="flex gap-1 overflow-x-auto border-t border-border px-3 py-1.5 lg:hidden">
          {NAV.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              className={({ isActive }) =>
                cn(
                  "flex shrink-0 items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium",
                  isActive ? "bg-teal-50 text-teal-800" : "text-slate-600"
                )
              }
            >
              <item.icon className="h-3.5 w-3.5" />
              {item.label}
            </NavLink>
          ))}
        </nav>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-6">
        <Outlet />
      </main>

      <footer className="border-t border-border bg-card">
        <div className="mx-auto max-w-7xl px-4 py-8">
          <div className="grid gap-6 md:grid-cols-3">
            <div>
              <p className="font-semibold">Mastering Scikit-Learn</p>
              <p className="mt-1 text-sm text-muted">
                From first principles to production - a two-book suite, an
                11-part engineering tutorial series, and Pipeline Quest, the 3D
                game that drills the concepts.
              </p>
            </div>
            <div>
              <p className="font-semibold">About the author</p>
              <p className="mt-1 text-sm text-muted">
                <strong>Sean Wong</strong> is an Enterprise Architect, AI-Native
                Full-Stack Developer, and ACTA-certified Technical Trainer based
                in Singapore, working at the intersection of agentic AI
                engineering and cybersecurity operations.
              </p>
            </div>
            <div>
              <p className="font-semibold">Downloads</p>
              <div className="mt-2 flex flex-col gap-2 text-sm">
                <a className="text-accent hover:underline" href={import.meta.env.BASE_URL + "content/books/main-book.pdf"} download>
                  Main Book (PDF)
                </a>
                <a className="text-accent hover:underline" href={import.meta.env.BASE_URL + "content/books/companion-workbook.pdf"} download>
                  Companion Workbook (PDF)
                </a>
                <span className="text-xs text-muted">
                  Draft Edition - complete and runnable, still open to feedback.
                </span>
              </div>
            </div>
          </div>
        </div>
      </footer>

      <SearchDialog open={searchOpen} onOpenChange={setSearchOpen} />
    </div>
  );
}
