import { useParams } from "react-router-dom";
import BookReader from "@/components/BookReader";

export default function BookPage() {
  const { bookId = "", chapterId } = useParams();
  return <BookReader key={`${bookId}/${chapterId ?? ""}`} bookId={bookId} chapterId={chapterId} />;
}
