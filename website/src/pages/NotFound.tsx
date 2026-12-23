import { Link } from "react-router-dom";
import { Button } from "@/components/ui/button";

export default function NotFound() {
  return (
    <div className="py-24 text-center">
      <p className="text-6xl font-extrabold text-primary">404</p>
      <p className="mt-3 text-muted">
        This route does not exist - but the SPA fallback (404.html) brought you
        here gracefully instead of a blank page.
      </p>
      <div className="mt-6 flex justify-center gap-3">
        <Button asChild><Link to="/">Go home</Link></Button>
        <Button variant="outline" asChild><Link to="/library">Learning Hub</Link></Button>
      </div>
    </div>
  );
}
