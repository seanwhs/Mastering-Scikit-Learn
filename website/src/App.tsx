import { BrowserRouter, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import Home from "./pages/Home";
import Library from "./pages/Library";
import BookPage from "./pages/BookPage";
import TutorialsPage from "./pages/TutorialsPage";
import TutorialPage from "./pages/TutorialPage";
import GamePage from "./pages/GamePage";
import UploaderPage from "./pages/UploaderPage";
import NotFound from "./pages/NotFound";

export default function App() {
  return (
    // The basename tracks Vite's configured base (VITE_BASE on GitHub Pages),
    // so the router stays correct in both monorepo and standalone deploys.
    <BrowserRouter basename={import.meta.env.BASE_URL}>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<Home />} />
          <Route path="/library" element={<Library />} />
          <Route path="/book/:bookId" element={<BookPage />} />
          <Route path="/book/:bookId/:chapterId" element={<BookPage />} />
          <Route path="/tutorials" element={<TutorialsPage />} />
          <Route path="/tutorials/:slug" element={<TutorialPage />} />
          <Route path="/game" element={<GamePage />} />
          <Route path="/uploader" element={<UploaderPage />} />
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
